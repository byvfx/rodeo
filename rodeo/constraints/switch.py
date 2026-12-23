"""Switching between constraints (HANDOFF §3.5, Phase 3): when one breaks, another takes over.

Houdini's constraint networks name a `next_constraint_name` and `next_constraint_type` for each constraint. Here
the successor is built with the scene, in whichever set it belongs to (`ConstraintSet`, `JointSet`, `GearSet`),
switched off, and a link says which constraint it waits for. Between time steps, after every set has measured
itself and broken what passed its strength (`update`), `Switches.apply` turns on the successors of the
constraints that broke and gives them their rest shape from the current pose (`reset`). A successor can have
a strength and a successor of its own (glue → cone twist → nothing). Each link fires once.

A constraint is "broken" when it has been active and no longer is, however it got there: by its strength, or because a rule of the
caller's set `active` to False (Houdini's breaks other than glue are such rules on the feedback attributes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class Switches:
    links: list = field(default_factory=list)       # [source set, source index, target set, target index, fired, armed]

    def link(self, source, source_index, target, target_index):
        """Constraints `target_index` of `target` take over when those of `source` break, one to one. The
        targets are switched off until then."""
        dev = source.active.device
        si = torch.as_tensor(source_index, dtype=torch.int64, device=dev)
        ti = torch.as_tensor(target_index, dtype=torch.int64, device=dev)
        if len(si) != len(ti):
            raise ValueError("a link pairs constraints one to one")
        target.active[ti] = False
        self.links.append([source, si, target, ti, torch.zeros(len(si), dtype=torch.bool, device=dev),
                           torch.zeros(len(si), dtype=torch.bool, device=dev)])
        self._arm()
        return self

    def _arm(self):
        """A link can fire once its source has been active: a successor that is still waiting is not broken."""
        for link in self.links:
            link[5] |= link[0].active[link[1]]

    def __len__(self):
        return sum(len(link[1]) for link in self.links)

    @torch.no_grad()
    def apply(self, q) -> int:
        """Turn on the successors of the constraints that have broken (call after every set's `update`).
        Returns how many switched. Sources are read before any target is turned on, so a chain moves one
        link per step."""
        ready = [armed & ~source.active[si] & ~fired for source, si, _, _, fired, armed in self.links]
        count = 0
        for (_, _, target, ti, fired, _), go in zip(self.links, ready):
            if bool(go.any()):
                target.reset(q, ti[go])
                target.active[ti[go]] = True
                fired |= go
                count += int(go.sum())
        self._arm()
        return count


@dataclass
class Release:
    """At `at` [s], constraints `rows` of `target` are switched off, once: broken by time rather than by their strength,
    so that their successors take over (`Switches.apply`, called after it). The crunch belts' wound ledgers stay glued
    until they are to bend: no strength holds a ledger up under gravity and gives to the field, whose pull bends it only
    about twice as hard (EXPERIMENTS.md, 2026-12-22)."""
    target: object
    rows: torch.Tensor
    at: float
    h: float
    step: int = 0
    done: bool = False

    def apply(self) -> int:
        """Call once per time step, before `Switches.apply`. Returns how many it switched off."""
        self.step += 1
        if self.done or self.step * self.h < self.at - 1e-9:
            return 0
        on = self.target.active[self.rows]
        self.target.active[self.rows] = False
        self.done = True
        return int(on.sum())
