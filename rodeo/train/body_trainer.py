"""Unsupervised training of the body network, mirroring NeDO's recipe (HANDOFF §7 Phase 2).

- Loss = the step objective E after one update. Its derivative w.r.t. the update is ∇E at the updated
  state, so no autograd through the physics is needed: `dq.backward(gradient=∇E(q + dq))`, one iteration
  deep, with the backward signal normalized per world (as NeDO normalizes per instance).
- Pool: several packed "world batches" (`scenes.worlds`), each one `AbdProblem` holding many small scenes.
  All worlds of a batch take one solver iteration per training step, driven by the network being trained.
- Iteration budget per time step drawn from {10, 20, 30}; a world is reset after a horizon drawn from the
  unlocked part of 1 → 128 steps (curriculum), or when it goes bad.

Differences from NeDO, on purpose: the body-level DAT truncation stays on during training (rigid bodies
that tunnel into each other give a meaningless unsigned-distance contact gradient and never recover), and
the truncation is treated as identity in the backward pass; no contact-stiffness ramp.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from ..abd.bodies import AffineBodies
from ..abd.energy_orth import orth_residual
from ..nn.body_gnn import BodyGNN, save_weights
from ..constraints.joint import JointSet
from ..scenes.fracture import build_constraints, constraint_arrays, make_joints, no_collide
from ..scenes.worlds import pack_worlds, random_world
from ..solvers.body_gnn import BodyGNNSolver
from ..solvers.problem import AbdParams, AbdProblem


@dataclass(frozen=True)
class TrainConfig:
    iterations: int = 100_000
    batches: int = 2                        # packed problems, visited round-robin
    worlds: int = 16                        # scenes per batch
    spacing: float = 2.0                    # grid pitch between worlds [m]
    stack_max: int = 20                     # largest random stack [boxes]
    pile_max: int = 30                      # largest random pile [pieces]
    pile_layers_max: int = 3                # most drop layers of a random pile
    constraint_worlds: float = 0.0          # share of worlds with glue or springs (Phase 3; 0: none)
    joint_worlds: float = 0.0               # share of worlds with joints (drawn before the constraint worlds)
    refresh_every: int = 0                  # iterations between replacing one batch by fresh scenes (0: never)
    density: tuple[float, float] = (300.0, 3000.0)     # per world, log-uniform [kg/m³]
    budgets: tuple[int, ...] = (10, 20, 30)
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    horizon_unlock: int = 2000              # training iterations between unlocking the next horizon
    horizon_max_active: int = 6
    kick_speeds: tuple[float, ...] = (0.0, 0.0, 0.3, 1.0)   # start velocity scale per reset [m/s]
    scale_by: str = "world"
    stretch_damping: float = 1.0
    stretch: str = "coupled"                # stretch step: "coupled" (whole body Hessian block) or "orth"
    inertial_start: bool = True
    optimizer: str = "muon"                 # "muon" (hidden matrices) + AdamW, or "adamw"
    weight_decay: float = 1.0e-6
    lr_start: float = 1.0e-4
    lr_end: float = 1.0e-7
    log_every: int = 200
    save_every: int = 10_000
    seed: int = 0


def learning_rate(cfg: TrainConfig, step: int) -> float:
    fraction = min(max(step / max(cfg.iterations, 1), 0.0), 1.0)
    return cfg.lr_start + 0.5 * (1 - math.cos(math.pi * fraction)) * (cfg.lr_end - cfg.lr_start)


def active_horizons(cfg: TrainConfig, step: int) -> tuple[int, ...]:
    count = min(1 + step // cfg.horizon_unlock, len(cfg.horizons)) if cfg.horizon_unlock else len(cfg.horizons)
    return cfg.horizons[max(0, count - cfg.horizon_max_active):count]


def build_optimizers(network: BodyGNN, cfg: TrainConfig) -> list[torch.optim.Optimizer]:
    """NeDO's split: Muon on the hidden weight matrices, AdamW on biases, norms and the output layers."""
    output = {id(p) for head in (network.direction_head, network.scale_head) for p in head[-1].parameters()}
    use_muon = cfg.optimizer == "muon" and hasattr(torch.optim, "Muon")
    matrix = [p for p in network.parameters() if use_muon and p.ndim == 2 and id(p) not in output]
    chosen = {id(p) for p in matrix}
    other = [p for p in network.parameters() if id(p) not in chosen]
    optimizers = [torch.optim.AdamW(other, lr=cfg.lr_start, weight_decay=cfg.weight_decay)]
    if matrix:
        optimizers.append(torch.optim.Muon(matrix, lr=cfg.lr_start, weight_decay=cfg.weight_decay,
                                           adjust_lr_fn="match_rms_adamw"))
    return optimizers


@dataclass
class Tally:
    """Running sums between two log lines."""
    residual: float = 0.0       # Σ end-of-step ‖∇E‖ / (g‖m‖) over worlds
    worlds: int = 0
    alpha: float = 0.0
    updates: int = 0
    steps: int = 0
    resets: int = 0
    bad: int = 0


class WorldBatch:
    """One packed problem of random scenes, rolled forward by the network one iteration at a time."""

    def __init__(self, network: BodyGNN, params: AbdParams, cfg: TrainConfig, seed: int, device="cuda"):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        worlds = [random_world(self.rng, stack_max=cfg.stack_max, pile_max=cfg.pile_max,
                               pile_layers_max=cfg.pile_layers_max, constraint_fraction=cfg.constraint_worlds,
                               joint_fraction=cfg.joint_worlds)
                  for _ in range(cfg.worlds)]
        meshes, world, self.metas = pack_worlds(worlds, cfg.spacing)
        low, high = cfg.density
        density_world = np.exp(self.rng.uniform(math.log(low), math.log(high), cfg.worlds))
        density = density_world[world]
        velocity = np.zeros((len(meshes), 3))
        arrays, constraint_world = [], []
        for meta in self.metas:                     # worlds with constraints (Phase 3)
            first, last = meta["bodies"]
            if "density_factor" in meta:
                density[first:last] *= np.asarray(meta["density_factor"])
            if "velocity" in meta:
                velocity[first:last] = meta["velocity"]
            if "spec" in meta and "joints" not in meta:
                arrays.append(constraint_arrays(meta, meta["spec"], first_body=first, shift=meta["shift"]))
                constraint_world += [meta["world"]] * len(arrays[-1]["a"])
        bodies, q0 = AffineBodies.from_meshes(meshes, density.tolist(), device=device, dtype=torch.float64)
        self.bodies, self.q0 = bodies, q0
        self.world = torch.as_tensor(world, device=device)
        self.launch = torch.as_tensor(velocity, dtype=q0.dtype, device=device)      # e.g. a thrown ball
        self.constraints = build_constraints(q0, arrays)
        self.constraint_world = torch.as_tensor(constraint_world, dtype=torch.int64, device=device)
        joints, apart = [], []
        for meta in self.metas:                     # worlds with joints: body numbers and points of the packed set
            if "joints" in meta:
                first, shift = meta["bodies"][0], meta["shift"]
                move = lambda ids: [int(i) + first if i >= 0 else -1 for i in ids]  # noqa: E731
                packed = {"joints": [{**g, "a": move(g["a"]), "b": move(g["b"]), "points": np.asarray(g["points"]) + shift}
                                     for g in meta["joints"]]}
                joints.append(make_joints(q0, packed, meta["spec"], bodies, params.dt))
                apart += no_collide(packed, meta["spec"])
        self.joints = JointSet.join(joints)
        self.problem = AbdProblem(bodies, q0, params, self.constraints, self.joints, apart)
        self.solver = BodyGNNSolver(self.problem, network, world=self.world, scale_by=cfg.scale_by,
                                    stretch_damping=cfg.stretch_damping, inertial_start=cfg.inertial_start,
                                    stretch=cfg.stretch)
        mass2 = torch.zeros(cfg.worlds, dtype=q0.dtype, device=device).index_add_(0, self.world, self.problem.mass ** 2)
        self.force_scale = params.gravity * mass2.sqrt()
        self.q, self.v = q0.clone(), torch.zeros_like(q0)
        self.steps_left = torch.zeros(cfg.worlds, dtype=torch.int64, device=device)
        self.iteration, self.budget, self.g = 0, 0, None

    # ---------------------------------------------------------------- episode bookkeeping

    def reset_worlds(self, mask: torch.Tensor, step: int):
        """Put the masked worlds back at their start pose with a random start velocity and a new horizon."""
        horizons = active_horizons(self.cfg, step)
        dev = self.q.device
        for w in mask.nonzero()[:, 0].tolist():
            bodies = self.world == w
            n = int(bodies.sum())
            speed = float(self.rng.choice(self.cfg.kick_speeds))
            linear = speed * torch.randn((n, 3), generator=self.generator, device=dev, dtype=self.q.dtype)
            omega = speed / self.bodies.radius[bodies, None] * 0.5 * torch.randn((n, 3), generator=self.generator,
                                                                                device=dev, dtype=self.q.dtype)
            a = self.q0[bodies][:, 1:]
            self.q[bodies] = self.q0[bodies]
            self.v[bodies] = torch.cat([linear[:, None], torch.cross(omega[:, None].expand(-1, 3, -1), a, dim=2)], 1)
            self.v[bodies, 0] += self.launch[bodies]
            if self.constraints is not None:        # broken constraints are whole again
                self.constraints.active[self.constraint_world == w] = True
            self.steps_left[w] = int(self.rng.choice(horizons))
        self.v *= self.problem.free
        self.solver.reset(mask[self.world])

    @torch.no_grad()
    def begin_step(self):
        self.problem.begin_step(self.q, self.v)
        self.q = self.solver.start_step(self.q)
        self.g = self.problem.gradient(self.q)
        self.iteration = 0
        self.budget = int(self.rng.choice(self.cfg.budgets))

    def world_norm(self, g: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(self.cfg.worlds, dtype=g.dtype, device=g.device)
        return total.index_add_(0, self.world, g.square().sum((1, 2))).sqrt()

    @torch.no_grad()
    def end_step(self, step: int, tally: Tally):
        relative = self.world_norm(self.g) / self.force_scale
        self.v = self.problem.end_step(self.q)
        self.q = self.q.clone()
        speed = torch.zeros(self.cfg.worlds, dtype=self.q.dtype, device=self.q.device)
        speed.scatter_reduce_(0, self.world, self.v[:, 0].norm(dim=1), reduce="amax", include_self=True)
        orth = torch.zeros_like(speed).scatter_reduce_(0, self.world, orth_residual(self.q), reduce="amax", include_self=True)
        bad = ~torch.isfinite(relative) | ~torch.isfinite(speed) | (speed > 30.0) | (orth > 0.1) | ~torch.isfinite(orth)
        good = ~bad
        tally.residual += float(relative[good].sum())
        tally.worlds += int(good.sum())
        tally.steps += 1
        tally.bad += int(bad.sum())
        self.steps_left -= 1
        reset = bad | (self.steps_left <= 0)
        if bad.any():   # scrub non-finite state before it reaches the next gradient call
            rows = bad[self.world]
            self.q[rows], self.v[rows] = self.q0[rows], 0.0
        tally.resets += int(reset.sum())
        self.reset_worlds(reset, step)
        self.begin_step()

    # ---------------------------------------------------------------- one training iteration

    def train_iteration(self, step: int, tally: Tally) -> int:
        """Forward, apply, backward. Returns the number of worlds that contributed a gradient."""
        if self.g is None:
            self.reset_worlds(torch.ones(self.cfg.worlds, dtype=torch.bool, device=self.q.device), step)
            self.begin_step()
        proposal = self.solver.propose(self.q, self.g)
        with torch.no_grad():
            q_new, alpha = self.problem.apply(self.q, proposal.dq.detach())
            g_new = self.problem.gradient(q_new)
        active = proposal.structure.active
        contributing = 0
        if bool(torch.isfinite(g_new).all()) and bool(active.any()):
            proposal.dq.backward(gradient=g_new * active.to(g_new.dtype)[:, None, None])
            contributing = int(torch.unique(self.world[active]).numel())
        self.solver.accept(proposal, alpha)
        tally.alpha += float(alpha[active].mean()) if bool(active.any()) else 1.0
        tally.updates += 1
        self.q, self.g = q_new, g_new
        self.iteration += 1
        if self.iteration >= self.budget:
            self.end_step(step, tally)
        return contributing


def train(network: BodyGNN, params: AbdParams, cfg: TrainConfig, out_dir, *, on_checkpoint=None, log=print,
          start_step: int = 0) -> Path:
    """Train in place. Writes train.jsonl and weights_<step>.pt / weights.pt into `out_dir`.

    `start_step` > 0 continues an interrupted run from weights the caller has already loaded: the schedules pick up
    at that step, but the optimizer state and the training worlds start fresh."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    network.train()
    optimizers = build_optimizers(network, cfg)
    parameters = [p for p in network.parameters()]
    t0 = time.monotonic()
    batches = [WorldBatch(network, params, cfg, cfg.seed * 1000 + i) for i in range(cfg.batches)]
    built = time.monotonic() - t0
    log(json.dumps({"event": "start", "parameters": sum(p.numel() for p in parameters),
                    "batches": [{"bodies": b.bodies.num_bodies, "triangles": len(b.bodies.faces),
                                 "kinds": [m["kind"] for m in b.metas],
                                 "constraints": 0 if b.constraints is None else len(b.constraints),
                                 "joints": 0 if b.joints is None else len(b.joints)}
                                for b in batches],
                    "build_seconds": round(built, 1), "start_step": start_step, "config": asdict(cfg)}))
    tally = Tally()
    started = time.monotonic()
    for step in range(start_step + 1, cfg.iterations + 1):
        rate = learning_rate(cfg, step)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = rate
        if cfg.refresh_every and step % cfg.refresh_every == 0 and step < cfg.iterations:
            count = step // cfg.refresh_every
            index = count % len(batches)
            batches[index] = None       # release the old problem before building the new one
            torch.cuda.empty_cache()
            batches[index] = WorldBatch(network, params, cfg, cfg.seed * 1000 + len(batches) + count - 1)
            b = batches[index]
            log(json.dumps({"event": "refresh", "step": step, "batch": index, "bodies": b.bodies.num_bodies,
                            "triangles": len(b.bodies.faces), "kinds": [m["kind"] for m in b.metas]}))
        contributing = batches[step % len(batches)].train_iteration(step, tally)
        grads = [p.grad for p in parameters if p.grad is not None]
        if contributing and all(bool(torch.isfinite(g).all()) for g in grads):
            torch._foreach_div_(grads, contributing)
            for optimizer in optimizers:
                optimizer.step()
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

        if step % cfg.log_every == 0 or step == cfg.iterations:
            record = {"step": step, "residual": tally.residual / max(tally.worlds, 1),
                      "alpha": tally.alpha / max(tally.updates, 1), "time_steps": tally.steps,
                      "resets": tally.resets, "bad": tally.bad, "horizons": list(active_horizons(cfg, step)),
                      "learning_rate": rate, "seconds": round(time.monotonic() - started, 1)}
            line = json.dumps(record)
            log(line)
            with (out_dir / "train.jsonl").open("a") as handle:
                handle.write(line + "\n")
            tally = Tally()
        if step % cfg.save_every == 0 or step == cfg.iterations:
            save_weights(out_dir / f"weights_{step:06d}.pt", network, step=step)
            save_weights(out_dir / "weights.pt", network, step=step)
            if on_checkpoint is not None:
                network.eval()
                on_checkpoint(step)
                network.train()
    return out_dir / "weights.pt"
