"""Force fields: every body in the field is pulled toward a target point that moves with time, and slowed by drag.

A "magnet" for shots where pieces float, gather and fall. Each body's centre p is pulled toward its target c(t) by
a spring per unit mass (stiffness k = ω²) that saturates at the acceleration `max_accel` a:

    V = m k s₀² (√(1 + s²/s₀²) − 1),   s = ‖p − c‖,  s₀ = a / k

which is ½ m k s² near the target and m a s far from it: the pull is m k s, never more than m a. Only the centre
is pulled, so the pieces keep turning as they please. Drag slows every point of the body in proportion to its
speed (force −γ m v at each point, γ = `drag` [1/s]): with q_start the pose at the start of the step,

    D = γ / (2h) ‖q − q_start‖²_M          (M the body's 4×4 mass matrix)

the same quadratic form as the inertia term, so it slows turning as well as moving. Both are added to the step's
energy like gravity: implicit, with exact gradients and Hessians, and no pair coupling.

Keys (`rodeo.constraints.field_keys.FieldKey`, sorted by start): targets `lift`, `point` or `off`, each reached
over its ramp from the key before; see that module. The key in force at a step is the one for the time at the end of
the step, (step + 1) h.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..abd import energy_inertia as EI
from .field_keys import FieldKey, keys_from, smoothstep, targets as key_targets  # noqa: F401  (FieldKey re-exported)


@dataclass
class FieldSet:
    body: torch.Tensor                # (N,) int64
    m4: torch.Tensor                  # (N, 4, 4)
    targets: list                     # one (N, 3) tensor per key (None for `off`)
    keys: list                        # FieldKey, sorted by start
    step: int = 0
    centre: torch.Tensor | None = None    # (N, 3) this step's target
    k: torch.Tensor | None = None         # (N,) ω² × presence (0 where no field)
    accel: torch.Tensor | None = None     # (N,) max_accel
    drag: torch.Tensor | None = None      # (N,) γ
    q_start: torch.Tensor | None = None
    h: float = 0.0

    @classmethod
    def build(cls, bodies, q0, keys, h, *, body=None, names=None, seed=0, group=None):
        """`keys`: FieldKey or dicts of its fields. `body`: the bodies in the field (default: every free body).
        `names`: one per body of `bodies` (default: their indices), for the per-piece random numbers; `group`: the
        end of a cut part's pieces' names (`field_keys.seed_names`)."""
        keys = keys_from(keys)
        dev, dt = q0.device, q0.dtype
        static = bodies.static.to(dev)
        body = torch.nonzero(~static).flatten() if body is None else torch.as_tensor(body, dtype=torch.int64, device=dev)
        if bool(static[body].any()):
            raise ValueError("a static body cannot be in a field")
        names = [str(i) for i in range(len(static))] if names is None else [str(n) for n in names]
        mine = [names[i] for i in body.tolist()]
        found = key_targets(keys, mine, q0[body, 0].detach().cpu().numpy(), seed, group)
        targets = [None if t is None else torch.as_tensor(t, dtype=dt, device=dev) for t in found]
        return cls(body, bodies.m4.to(dt).to(dev)[body], targets, keys, h=h)

    def __len__(self):
        return len(self.body)

    def _state(self, i):
        """(target (N,3) or None, k, a, γ) of key i (i < 0: no field)."""
        if i < 0 or self.targets[i] is None:
            drag = self.keys[i].drag if i >= 0 else 0.0
            return None, 0.0, float("inf"), drag
        key = self.keys[i]
        return self.targets[i], key.omega ** 2, key.max_accel, key.drag

    def at(self, t: float):
        """(centre (N,3), k (N,), max_accel (N,), drag (N,)) at time t: the last key started by t, blended in from
        the one before over its ramp."""
        n, dev, dt = len(self.body), self.m4.device, self.m4.dtype
        i = max([j for j, key in enumerate(self.keys) if key.start <= t + 1e-12], default=-1)
        c1, k1, a1, g1 = self._state(i)
        w = 1.0 if i < 0 or self.keys[i].ramp == 0 else smoothstep((t - self.keys[i].start) / self.keys[i].ramp)
        c0, k0, a0, g0 = self._state(i - 1) if i >= 0 else (None, 0.0, float("inf"), 0.0)
        if c1 is None and c0 is None:
            centre = torch.zeros(n, 3, dtype=dt, device=dev)
        elif c1 is None or c0 is None:      # field coming on or going off: no target to blend from or to
            centre = (c1 if c1 is not None else c0).clone()
        else:
            centre = (1 - w) * c0 + w * c1
        k = (1 - w) * k0 + w * k1
        a = a1 if c1 is not None else a0       # the cap of the key whose target is pulled toward
        full = lambda x: torch.full((n,), float(x), dtype=dt, device=dev)  # noqa: E731
        return centre, full(k), full(a), full((1 - w) * g0 + w * g1)

    def begin_step(self, q):
        self.q_start = q[self.body].clone()
        self.centre, self.k, self.accel, self.drag = self.at((self.step + 1) * self.h)

    def _pull(self, q):
        """d = p − c (N,3), m (N,), r = √(1 + s²/s₀²) (N,), 1/s₀² (N,)."""
        d = q[self.body, 0] - self.centre
        m = self.m4[:, 0, 0]
        inv = torch.where(torch.isfinite(self.accel) & (self.k > 0), (self.k / self.accel) ** 2, torch.zeros_like(self.k))
        r = torch.sqrt(1.0 + (d * d).sum(1) * inv)
        return d, m, r, inv

    def value(self, q, h):
        d, m, r, inv = self._pull(q)
        s2 = (d * d).sum(1)
        pull = (m * self.k * s2 / (1.0 + r)).sum()            # = m k s₀² (r − 1)
        e = q[self.body] - self.q_start
        drag = (self.drag / (2 * h) * (e * (self.m4 @ e)).sum((1, 2))).sum()
        return pull + drag

    def gradient(self, q, h):
        d, m, r, _ = self._pull(q)
        g = (self.drag / h)[:, None, None] * (self.m4 @ (q[self.body] - self.q_start))
        g[:, 0] += (m * self.k / r)[:, None] * d
        out = torch.zeros_like(q)
        out.index_add_(0, self.body, g)
        return out

    def hessian(self, q, h, *, psd=True):
        """(diag (B,12,12), no off-diagonal pairs): drag γ/h M ⊗ I₃ plus, on the centre's 3×3 block,
        m k (I/r − d dᵀ/(s₀² r³)), positive definite as it is (its smallest eigenvalue is m k / r³)."""
        d, m, r, inv = self._pull(q)
        blocks = (self.drag / h)[:, None, None] * EI.inertia_hessian(self.m4, 1.0)
        eye = torch.eye(3, dtype=q.dtype, device=q.device)
        blocks[:, :3, :3] += (m * self.k)[:, None, None] * (eye / r[:, None, None]
                                                            - (inv / r ** 3)[:, None, None] * d[:, :, None] * d[:, None, :])
        diag = torch.zeros(q.shape[0], 12, 12, dtype=q.dtype, device=q.device)
        diag.index_add_(0, self.body, blocks)
        return (diag, torch.zeros((0, 2), dtype=torch.int64, device=q.device),
                torch.zeros((0, 12, 12), dtype=q.dtype, device=q.device))

    @torch.no_grad()
    def update(self, q, h: float | None = None) -> int:
        """End of a step: count it. Returns 0 (nothing switches)."""
        self.step += 1
        return 0

    def distance(self, q) -> torch.Tensor:
        """(N,) distance of each body's centre from this step's target."""
        return (q[self.body, 0] - self.centre).norm(dim=1)
