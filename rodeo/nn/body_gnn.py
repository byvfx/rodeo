"""Trained body network (HANDOFF §3.4 B): one node per body, edges between bodies in contact.

Same skeleton as NeDO's `LearnedOptimizer` (encoder → mean aggregation blocks → direction head + pooled
step-scale head, tanh directions, multiplicative log step scales, normalized backward), with these changes
for rigid bodies:

- A node is a body. Its input is the gradient in rigid coordinates (force, torque / body radius: both in
  newtons), the previous iteration's gradient, and the previous applied update (translation, rotation ×
  radius: both in metres), plus two flags (near the ground, static). 6 + 6 + 6 + 2 = 20 channels.
- The output is a rigid direction per body (translation, rotation × radius). The stiff stretch block is not
  learned (see `rigid_basis.stretch_step`).
- Edges are body pairs with a detected contact candidate, with the unit vector between the two centres as
  an edge feature, plus a self loop. NeDO has mesh edges only; free rigid bodies have none.
- Several scenes ("segments") are packed into one graph. Gradients are normalized per segment and each
  segment has its own two step scales (translation, rotation). A segment is a world, or a contact island.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

MIN_LOG_SCALE = -20.0
NODE_CHANNELS = 20          # without constraints; one more flag with them, two more with joints
EDGE_CHANNELS = 4           # without constraints; two more with them, three more with joints


@dataclass(frozen=True)
class BodyGNNConfig:
    width: int = 96
    depth: int = 2                  # aggregation steps (NeDO: 1)
    normalization: str = "joint"    # "joint": one gradient RMS per segment; "split": force and torque separately
    edge_features: bool = True      # False: edges carry no geometry (pure connectivity, like NeDO)
    initial_scale: float = 1.0e-4   # first step length [m]
    constraints: bool = False       # Phase 3: constraint edges and a world-anchor flag in the input
    joints: bool = False            # joint and gear edges (flag, linear and angular stiffness), world-joint flags

    @property
    def node_channels(self) -> int:
        return NODE_CHANNELS + int(self.constraints) + 2 * int(self.joints)

    @property
    def edge_channels(self) -> int:
        return EDGE_CHANNELS + 2 * int(self.constraints) + 3 * int(self.joints)


@dataclass
class BodyHistory:
    last_gradient: torch.Tensor     # (B, 6) force, torque / radius of the previous iteration
    last_update: torch.Tensor       # (B, 6) applied translation, rotation × radius of the previous iteration
    log_scale: torch.Tensor         # (S, 2) log step length per segment: translation, rotation × radius

    def detach(self) -> "BodyHistory":
        return BodyHistory(self.last_gradient.detach(), self.last_update.detach(), self.log_scale.detach())


@dataclass
class BodyGraph:
    src: torch.Tensor               # (E,) int64, self loops included
    dst: torch.Tensor               # (E,)
    attr: torch.Tensor              # (E, 4) float32: unit vector dst → src, and 1 for a contact edge (0: self loop)
    inv_degree: torch.Tensor        # (B,) float32: 1 / incoming edges


def build_graph(pairs: torch.Tensor, centres: torch.Tensor, *, edge_features: bool = True,
                contact: torch.Tensor | None = None, constraint: torch.Tensor | None = None,
                joint: torch.Tensor | None = None) -> BodyGraph:
    """Graph from unique body pairs (K, 2) with a < b: both directions plus a self loop per body.

    With `constraint` (K,) the edges have 6 channels: unit vector, in contact (`contact`, (K,) bool),
    constrained (constraint > 0), and `constraint` itself, the pair's relative constraint stiffness.
    With `joint` (K, 2) three more: joined by a joint or gear (any entry > 0), and the pair's relative linear
    and angular joint stiffness."""
    count = centres.shape[0]
    own = torch.arange(count, device=centres.device)
    src = torch.cat([own, pairs[:, 0], pairs[:, 1]])
    dst = torch.cat([own, pairs[:, 1], pairs[:, 0]])
    channels = EDGE_CHANNELS + (2 if constraint is not None else 0) + (3 if joint is not None else 0)
    attr = torch.zeros((len(src), channels), dtype=torch.float32, device=centres.device)
    if edge_features and len(pairs):
        offset = (centres[src[count:]] - centres[dst[count:]]).float()
        attr[count:, :3] = offset / offset.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if constraint is None:
        attr[count:, 3] = 1.0
    else:
        attr[count:, 3] = contact.float().repeat(2)
        attr[count:, 4] = (constraint > 0).float().repeat(2)
        attr[count:, 5] = constraint.float().repeat(2)
    if joint is not None:
        attr[count:, -3] = (joint > 0).any(1).float().repeat(2)
        attr[count:, -2:] = joint.float().repeat(2, 1)
    degree = torch.bincount(dst, minlength=count).clamp_min(1)
    return BodyGraph(src, dst, attr, 1.0 / degree.float())


def soft_clip(value: torch.Tensor) -> torch.Tensor:
    return 10.0 * torch.tanh(value / 10.0)


def segment_rms(value: torch.Tensor, active: torch.Tensor, segment: torch.Tensor, segments: int) -> torch.Tensor:
    """RMS of `value` (B, C) over the active bodies of each segment → (S,). Zero where a segment is empty."""
    weight = active.to(value.dtype)
    peak = torch.zeros(segments, dtype=value.dtype, device=value.device)
    peak.scatter_reduce_(0, segment, value.abs().amax(1) * weight, reduce="amax", include_self=True)
    scaled = value / torch.where(peak > 0, peak, torch.ones_like(peak))[segment, None]
    total = torch.zeros_like(peak).index_add_(0, segment, scaled.square().sum(1) * weight)
    entries = torch.zeros_like(peak).index_add_(0, segment, weight) * value.shape[1]
    return peak * (total / entries.clamp_min(1)).sqrt()


class SegmentNormalizeBackward(torch.autograd.Function):
    """Identity forward; backward rescales the incoming gradient to unit L2 norm per segment (as NeDO's
    `NormalizeBackward` does per instance), so a segment's loss scale never reaches the weights."""

    @staticmethod
    def forward(ctx, value, segment, segments):
        ctx.save_for_backward(segment)
        ctx.segments = segments
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        (segment,) = ctx.saved_tensors
        peak = torch.zeros(ctx.segments, dtype=gradient.dtype, device=gradient.device)
        peak.scatter_reduce_(0, segment, gradient.abs().amax(1), reduce="amax", include_self=True)
        scaled = gradient / torch.where(peak > 0, peak, torch.ones_like(peak))[segment, None]
        norm = torch.zeros_like(peak).index_add_(0, segment, scaled.square().sum(1)).sqrt()
        return scaled / torch.where(norm > 0, norm, torch.ones_like(norm))[segment, None], None, None


class ContactBlock(nn.Module):
    """NeDO's `MeanGraphBlock` with an edge feature in the message."""

    def __init__(self, width: int, edge_channels: int = EDGE_CHANNELS):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.message = nn.Linear(width + edge_channels, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, graph: BodyGraph) -> torch.Tensor:
        message = self.message(torch.cat([self.norm1(x)[graph.src], graph.attr.to(x.dtype)], 1))
        mean = torch.zeros_like(x).index_add_(0, graph.dst, message) * graph.inv_degree[:, None].to(x.dtype)
        x = x + mean
        return x + self.mlp(self.norm2(x))


class BodyGNN(nn.Module):
    def __init__(self, config: BodyGNNConfig = BodyGNNConfig()):
        super().__init__()
        assert config.normalization in ("joint", "split")
        self.config = config
        w = config.width
        self.input_encoder = nn.Sequential(nn.Linear(config.node_channels, w), nn.SiLU(), nn.Linear(w, w))
        self.blocks = nn.ModuleList(ContactBlock(w, config.edge_channels) for _ in range(config.depth))
        self.output_norm = nn.LayerNorm(w)
        self.direction_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 6))
        self.scale_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))
        nn.init.zeros_(self.direction_head[-1].weight)
        nn.init.zeros_(self.direction_head[-1].bias)
        nn.init.zeros_(self.scale_head[-1].weight)
        nn.init.constant_(self.scale_head[-1].bias, math.log(3.0))   # controller starts at 0: scale unchanged

    def initial_history(self, bodies: int, segments: int, device) -> BodyHistory:
        zeros = torch.zeros((bodies, 6), dtype=torch.float64, device=device)
        scale = torch.full((segments, 2), math.log(self.config.initial_scale), dtype=torch.float64, device=device)
        return BodyHistory(zeros, zeros.clone(), scale)

    def features(self, gradient: torch.Tensor, history: BodyHistory, active: torch.Tensor,
                 segment: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
        """Node features (B, 20) float32. `gradient` (B, 6) float64; `active` marks bodies the network moves."""
        segments = history.log_scale.shape[0]
        mask = ~active[:, None]
        g = gradient.detach().masked_fill(mask, 0)
        last = history.last_gradient.masked_fill(mask, 0)
        tiny = torch.finfo(g.dtype).tiny
        if self.config.normalization == "split":
            rms = torch.stack([segment_rms(g[:, :3], active, segment, segments),
                               segment_rms(g[:, 3:], active, segment, segments)], 1)
        else:
            rms = segment_rms(g, active, segment, segments)[:, None].expand(-1, 2)
        rms = rms.clamp_min(tiny)[segment].repeat_interleave(3, dim=1)
        scale = history.log_scale.exp().clamp_min(tiny)[segment].repeat_interleave(3, dim=1)
        update = history.last_update.masked_fill(mask, 0)
        return torch.cat([soft_clip(g / rms), soft_clip(last / rms), soft_clip(update / scale),
                          flags.to(g.dtype)], 1).float()

    def forward(self, features: torch.Tensor, graph: BodyGraph, active: torch.Tensor, segment: torch.Tensor,
                log_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """→ (update (B, 6) float64 = step length × direction, zero for inactive bodies; new log_scale (S, 2))."""
        segments = log_scale.shape[0]
        hidden = self.input_encoder(features)
        for block in self.blocks:
            hidden = block(hidden, graph)
        hidden = self.output_norm(hidden)
        direction = torch.tanh(self.direction_head(hidden)).masked_fill(~active[:, None], 0)
        direction = SegmentNormalizeBackward.apply(direction, segment, segments)
        weight = active.to(hidden.dtype)[:, None]
        pooled = torch.zeros((segments, hidden.shape[1]), dtype=hidden.dtype, device=hidden.device)
        pooled = pooled.index_add(0, segment, hidden * weight)
        count = torch.zeros(segments, dtype=hidden.dtype, device=hidden.device).index_add(0, segment, weight[:, 0])
        pooled = pooled / count.clamp_min(1)[:, None]
        controller = 2.0 * torch.tanh(self.scale_head(pooled) / 2.0) - 1.0
        controller = SegmentNormalizeBackward.apply(controller, torch.arange(segments, device=hidden.device), segments)
        new_log_scale = (log_scale + controller.to(log_scale.dtype)).clamp_min(MIN_LOG_SCALE)
        step = new_log_scale.exp()[segment].repeat_interleave(3, dim=1)
        return step * direction.to(log_scale.dtype), new_log_scale


def save_weights(path, network: BodyGNN, **extra) -> None:
    torch.save({"config": asdict(network.config), "network": network.state_dict(), **extra}, path)


def load_weights(path, device="cuda") -> BodyGNN:
    payload = torch.load(path, map_location=device, weights_only=True)
    network = BodyGNN(BodyGNNConfig(**payload["config"])).to(device)
    network.load_state_dict(payload["network"])
    return network.eval()
