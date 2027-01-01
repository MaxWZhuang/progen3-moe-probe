from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, get_args

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Float32, Int64
from torch import Tensor, nn

__all__ = [
    "Cached",
    "LearnedRouter",
    "Mode",
    "Override",
    "Route",
    "Transition",
    "cached",
    "change_one",
    "overrides",
]

Mode = Literal["recompute_softmax", "flipped_only_donor_weights", "all_site_donor_weights"]

_MODES: tuple[str, ...] = get_args(Mode)
_LAYER_BLOCKS: tuple[tuple[int, ...], ...] = (
    tuple(range(5)),
    tuple(range(5, 12)),
    tuple(range(12, 17)),
    tuple(range(12)),
)
_EXPERTS = 8
_TOKENS: Final = "tokens"
_LOW_PRECISION = (torch.bfloat16, torch.float16)
_CELLS = tuple(f"{src}/{gate}" for src in ("A", "D") for gate in ("G_F", "G_Fq", "G_Bq"))
_TRANSITIONS = (
    ("A/G_F", "A/G_Bq"),
    ("A/G_F", "A/G_Fq"),
    ("A/G_Fq", "A/G_Bq"),
    ("A/G_F", "D/G_F"),
    ("A/G_F", "D/G_Fq"),
    ("A/G_F", "D/G_Bq"),
    ("D/G_F", "D/G_Bq"),
)


@dataclass(frozen=True, slots=True, eq=False)
class Override:
    """Donor top-2 ids on sites where `mask` holds; donor weights are required by the donor-weight modes."""

    indices: Int64[Tensor, "*dims 2"]
    mask: Bool[Tensor, "*dims"]
    mode: Mode = "recompute_softmax"
    weights: Float[Tensor, "*dims 2"] | None = None
    low_precision: bool = False

    def __post_init__(self) -> None:
        if self.mode not in _MODES:
            raise ValueError(f"unsupported mode: {self.mode!r}")
        if self.indices.dtype != torch.int64 or self.indices.ndim < 1 or self.indices.shape[-1] != 2:
            raise ValueError("indices must be int64 with trailing dimension 2")
        if self.mask.dtype != torch.bool or self.mask.shape != self.indices.shape[:-1]:
            raise ValueError("mask must be bool with the leading shape of indices")
        if self.mode != "recompute_softmax":
            w = self.weights
            if w is None or not w.is_floating_point() or w.shape != self.indices.shape:
                raise ValueError("donor-weight modes require floating weights shaped like indices")


@dataclass(frozen=True, slots=True, eq=False)
class Route:
    """Applied top-2 decision, top-3 gaps, and the replay-local native decision."""

    indices: Int64[Tensor, "*dims 2"]
    weights: Float[Tensor, "*dims 2"]
    logit_margin: Float[Tensor, "*dims"]
    prob_margin: Float[Tensor, "*dims"]
    native_indices: Int64[Tensor, "*dims 2"]
    native_weights: Float[Tensor, "*dims 2"]
    low_precision: bool = False

    def __post_init__(self) -> None:
        shape = self.indices.shape
        parts = (self.weights, self.logit_margin, self.prob_margin, self.native_indices, self.native_weights)
        if any(t.device != self.indices.device for t in parts):
            raise ValueError("all route tensors must share one device")
        if self.indices.dtype != torch.int64 or self.native_indices.dtype != torch.int64:
            raise ValueError("indices must be int64")
        if len(shape) < 1 or shape[-1] != 2 or self.native_indices.shape != shape:
            raise ValueError("indices must have trailing dimension 2 and match native_indices")
        for w in (self.weights, self.native_weights):
            if not w.is_floating_point() or w.shape != shape:
                raise ValueError("weights must be floating and shaped like indices")
        for m in (self.logit_margin, self.prob_margin):
            if not m.is_floating_point() or m.shape != shape[:-1]:
                raise ValueError("margins must be floating with the leading shape of indices")
        if self.indices.numel() == 0:
            raise ValueError("routes must be nonempty")


class LearnedRouter(nn.Module):
    """Bias-free 8-way softmax, top-2 selection and L1 renormalization. Each native margin is the
    second-largest minus third-largest logit or probability, independent of any replayed pair.
    """

    def __init__(self, hidden: int, *, dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu") -> None:
        super().__init__()
        if hidden <= 0:
            raise ValueError("hidden must be positive")
        self.layer = nn.Linear(hidden, _EXPERTS, bias=False, dtype=dtype, device=device)

    def forward(
        self,
        x: Float[Tensor, "tokens hidden"],
        *,
        pre_downcast: Float32[Tensor, "tokens hidden"] | None = None,
        override: Override | None = None,
    ) -> Route:
        """Route `x` with `override` replacing masked sites.
        `pre_downcast` is the normalized activation before the dtype cast, used for FP32 gating.
        """
        if x.ndim != 2 or x.shape[1] != self.layer.in_features or not x.is_floating_point():
            raise ValueError("x must be a floating (tokens, hidden) tensor")
        if pre_downcast is not None and (
            pre_downcast.shape != x.shape
            or pre_downcast.dtype != torch.float32
            or pre_downcast.device != x.device
        ):
            raise ValueError("pre_downcast must be float32 with the shape and device of x")
        tokens = x.shape[0]
        low = x.dtype == torch.bfloat16
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight = self.layer.weight
            logits = F.linear(x, weight) if pre_downcast is None else F.linear(pre_downcast, weight.float())
            probs = logits.softmax(dim=-1)
            top_probs, native_idx = torch.topk(probs, 2, dim=-1)
            native_w = (top_probs / top_probs.sum(dim=-1, keepdim=True)).to(x.dtype)
            top3_z = torch.topk(logits.float(), 3, dim=-1).values
            top3_p = torch.topk(probs, 3, dim=-1).values.float()
            logit_margin = top3_z[:, 1] - top3_z[:, 2]
            prob_margin = top3_p[:, 1] - top3_p[:, 2]
            native = Route(native_idx, native_w, logit_margin, prob_margin, native_idx, native_w, low)
            if override is None:
                return native
            if override.indices.numel() != 2 * tokens or override.mask.numel() != tokens:
                raise ValueError("override must cover exactly the routed tokens")
            forced = override.indices.reshape(tokens, 2)
            mask = override.mask.reshape(tokens, 1)
            if override.mode == "recompute_softmax":
                idx = torch.where(mask, forced, native_idx)
                gathered = probs.gather(-1, idx)
                denom = gathered.sum(dim=-1, keepdim=True)
                positive = denom > 0
                fallback = logits.float().gather(-1, idx).softmax(dim=-1).to(probs.dtype)
                safe = torch.where(positive, denom, torch.ones_like(denom))
                recomputed = torch.where(positive, gathered / safe, fallback).to(x.dtype)
                wts = torch.where(mask, recomputed, native_w)
                return Route(idx, wts, logit_margin, prob_margin, native_idx, native_w, low)
            if override.weights is None:
                raise ValueError("donor-weight modes require weights")
            donor_w = override.weights.reshape(tokens, 2).to(x.dtype)
            apply = mask
            if override.mode == "flipped_only_donor_weights":
                same = (forced.sort(dim=-1).values == native_idx.sort(dim=-1).values).all(dim=-1, keepdim=True)
                apply = mask & ~same
            idx = torch.where(apply, forced, native_idx)
            wts = torch.where(apply, donor_w, native_w)
            source_low = override.low_precision or override.weights.dtype == torch.bfloat16
            return Route(idx, wts, logit_margin, prob_margin, native_idx, native_w, low or source_low)


def _donor_checks(route: Route) -> Tensor:
    """Device flags: ids in [0,8), distinct ids, weights in [0,1], |sum(weights) - 1| <= tolerance."""
    idx, w = route.indices, route.weights
    tol = 2.0**-6 if route.low_precision or w.dtype in _LOW_PRECISION else 1e-6
    sums = w.to(torch.float64).sum(dim=-1)
    return torch.stack(
        [
            ((idx >= 0) & (idx < _EXPERTS)).all(),
            (idx[..., 0] != idx[..., 1]).all(),
            (torch.isfinite(w) & (w >= 0) & (w <= 1)).all(),
            ((sums - 1).abs() <= tol).all(),
        ]
    )


def _registered(chosen: tuple[int, ...], count: int) -> bool:
    """True for a registered band, the cumulative range [0,12), or one in-range layer."""
    if len(chosen) == 1:
        return 0 <= chosen[0] < count
    return chosen in _LAYER_BLOCKS and chosen[-1] < count


def overrides(
    routes: Sequence[Route],
    *,
    exclude: int | None = None,
    pin: int | None = None,
    layers: Sequence[int] | None = None,
    mode: Mode = "recompute_softmax",
) -> dict[int, Override]:
    """Donor overrides per layer; sites are all positions except `exclude`, or positions `< pin`."""
    if mode not in _MODES:
        raise ValueError(f"unsupported mode: {mode!r}")
    if exclude is not None and pin is not None:
        raise ValueError("exclude and pin are mutually exclusive")
    if not routes:
        raise ValueError("routes must be nonempty")
    first = routes[0]
    if any(r.indices.shape != first.indices.shape or r.indices.device != first.indices.device for r in routes):
        raise ValueError("routes must share one shape and device")
    if first.indices.ndim != 3:
        raise ValueError("donor routes must have shape (batch, length, 2)")
    chosen = tuple(range(len(routes))) if layers is None else tuple(layers)
    if layers is not None and not _registered(chosen, len(routes)):
        raise ValueError("layers must be a band, range(12), or one layer within the captured routes")
    flags = torch.stack([_donor_checks(routes[layer]) for layer in chosen]).tolist()
    for layer, row in zip(chosen, flags, strict=True):
        failed = [n for n, ok in zip(("ids", "distinct", "weights", "sum"), row, strict=True) if not ok]
        if failed:
            raise ValueError(f"layer {layer}: invalid donor routing ({', '.join(failed)})")
    out: dict[int, Override] = {}
    for layer in chosen:
        route = routes[layer]
        batch, length = route.indices.shape[:2]
        pos = torch.arange(length, device=route.indices.device)
        if exclude is not None:
            if not 0 <= exclude < length:
                raise ValueError("exclude outside the sequence")
            keep = pos != exclude
        elif pin is not None:
            if not 0 <= pin <= length:
                raise ValueError("pin outside the sequence")
            keep = pos < pin
        else:
            keep = torch.ones(length, dtype=torch.bool, device=pos.device)
        weights = None if mode == "recompute_softmax" else route.weights.clone()
        source_low = route.low_precision or route.weights.dtype == torch.bfloat16
        out[layer] = Override(
            route.indices.clone(), keep.expand(batch, length).clone(), mode, weights, weights is not None and source_low
        )
    return out


def change_one(
    indices: Int64[Tensor, "layers seq 2"],
    logits: Float[Tensor, "layers seq 8"],
    layer: int,
    slot: int,
) -> Int64[Tensor, "layers seq 2"]:
    """Copy of `indices` with the second id at `(layer, slot)` set to the highest-logit excluded id; lower id wins ties."""
    if indices.ndim != 3 or indices.shape[-1] != 2 or logits.shape != (*indices.shape[:2], _EXPERTS):
        raise ValueError("indices must be (layers, seq, 2) and logits (layers, seq, 8)")
    if not (0 <= layer < indices.shape[0] and 0 <= slot < indices.shape[1]):
        raise ValueError("layer or slot out of range")
    row = logits[layer, slot].to(torch.float64)
    if not bool(torch.isfinite(row).all()):
        raise ValueError("logits must be finite")
    ids = torch.arange(_EXPERTS, device=indices.device)
    taken = (ids.unsqueeze(-1) == indices[layer, slot]).any(dim=-1)
    masked = torch.where(taken, torch.full_like(row, -torch.inf), row)
    best = torch.where(~taken & (masked == masked.max()), ids, torch.full_like(ids, _EXPERTS)).min()
    out = indices.clone()
    out[layer, slot, 1] = best
    return out


@dataclass(frozen=True, slots=True, eq=False)
class Transition:
    """Unordered top-2 set flip, and L1 and L2 distances between expert-space weight vectors."""

    flip: Bool[Tensor, _TOKENS]
    l1: Float[Tensor, _TOKENS]
    l2: Float[Tensor, _TOKENS]

    def __post_init__(self) -> None:
        if self.flip.dtype != torch.bool or self.l1.shape != self.flip.shape or self.l2.shape != self.flip.shape:
            raise ValueError("flip must be bool and l1, l2 must share its shape")


@dataclass(frozen=True, slots=True, eq=False)
class Cached:
    """Six gate cells (source x gate), seven ordered transitions, and two integer interaction residuals."""

    cells: Mapping[str, Route]
    transitions: Mapping[str, Transition]
    interaction: Mapping[str, Int64[Tensor, _TOKENS]]

    def __post_init__(self) -> None:
        if tuple(self.cells) != _CELLS:
            raise ValueError("cells must be the six source-gate pairs")
        if tuple(self.transitions) != tuple(f"{p}->{q}" for p, q in _TRANSITIONS):
            raise ValueError("transitions must be the seven ordered pairs")
        if tuple(self.interaction) != ("G_Fq", "G_F"):
            raise ValueError("interaction must hold G_Fq and G_F")


def _scatter(route: Route) -> Tensor:
    """Float64 expert-space weights, shape `(..., 8)`."""
    zeros = torch.zeros(*route.indices.shape[:-1], _EXPERTS, dtype=torch.float64, device=route.indices.device)
    return zeros.scatter(-1, route.indices, route.weights.to(torch.float64))


def cached(
    router: LearnedRouter,
    fp32_path_states: Float32[Tensor, "tokens hidden"],
    bf16_path_states: Float32[Tensor, "tokens hidden"],
    *,
    synthetic: bool = False,
) -> Cached:
    """2x3 gate cells and seven transitions from two states, FP32 before downcast on either source path.
    Real BF16 cells need an accelerator, so CPU input fails closed as pending_hardware_verification.
    With `synthetic=True` all cells are FP32 on CPU, for unit tests only.
    """
    if (
        fp32_path_states.ndim != 2
        or fp32_path_states.shape != bf16_path_states.shape
        or fp32_path_states.dtype != torch.float32
        or bf16_path_states.dtype != torch.float32
    ):
        raise ValueError("path states must be float32 tensors of one (tokens, hidden) shape")
    if (
        fp32_path_states.device != bf16_path_states.device
        or fp32_path_states.shape[1] != router.layer.in_features
    ):
        raise ValueError("path states must share a device and match the router width")
    if synthetic and (fp32_path_states.device.type != "cpu" or router.layer.weight.dtype != torch.float32):
        raise ValueError("synthetic evaluation is CPU only with float32 gate weights")
    if not synthetic:
        if fp32_path_states.device.type == "cpu":
            raise RuntimeError(
                "BF16 gate cells require accelerator hardware: pending_hardware_verification"
            )
        if router.layer.weight.dtype != torch.bfloat16:
            raise ValueError("BF16 gate cells require bfloat16 gate weights")
    cells: dict[str, Route] = {}
    with torch.no_grad():
        for src, state in (("A", fp32_path_states), ("D", bf16_path_states)):
            full = router(state, pre_downcast=state)
            if synthetic:
                cells.update({f"{src}/G_F": full, f"{src}/G_Fq": full, f"{src}/G_Bq": full})
                continue
            rounded = state.to(torch.bfloat16)
            cells[f"{src}/G_F"] = full
            cells[f"{src}/G_Fq"] = router(rounded.float(), pre_downcast=rounded.float())
            cells[f"{src}/G_Bq"] = router(rounded)
        transitions: dict[str, Transition] = {}
        for p, q in _TRANSITIONS:
            diff = _scatter(cells[p]) - _scatter(cells[q])
            flip = (cells[p].indices.sort(dim=-1).values != cells[q].indices.sort(dim=-1).values).any(dim=-1)
            transitions[f"{p}->{q}"] = Transition(flip, diff.abs().sum(dim=-1), torch.linalg.vector_norm(diff, ord=2, dim=-1))
    total = transitions["A/G_F->D/G_Bq"].flip.to(torch.int64)
    local = transitions["A/G_F->A/G_Bq"].flip.to(torch.int64)
    interaction = {
        "G_Fq": total - local - transitions["A/G_F->D/G_Fq"].flip.to(torch.int64),
        "G_F": total - local - transitions["A/G_F->D/G_F"].flip.to(torch.int64),
    }
    return Cached(cells, transitions, interaction)
