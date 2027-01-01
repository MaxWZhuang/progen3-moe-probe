from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .model import ProGen3
from .routing import Cached, LearnedRouter, Mode, Route, cached, change_one, overrides
from .scoring import Score, layout, score
from .types import ARM_ORDER, Arm, Direction

__all__ = ("Control", "Paths", "precision_paths", "prefix_control")

_RECOMPUTE: Mode = "recompute_softmax"
_DONOR: Mode = "all_site_donor_weights"


@dataclass(frozen=True, slots=True, eq=False)
class Paths:
    """Eight precision-path scores and anchor counts (layers, layers, 1) are always retained.

    Only `capture=True` retains each score's activation trace and six cached gate cells per layer.
    """

    scores: tuple[Score, ...]
    cells: tuple[Cached, ...] | None
    anchors: tuple[int, int, int]
    synthetic: bool

    def __post_init__(self) -> None:
        if len(self.scores) != len(ARM_ORDER):
            raise ValueError("paths need eight scores")
        captured = self.cells is not None
        if any((s.output is not None) != captured for s in self.scores):
            raise ValueError("scores and cells must all be captured or all be lean")
        layers, matched, last = self.anchors
        if layers <= 0 or matched != layers or last != 1:
            raise ValueError("anchor counts must be (layers, layers, 1) with positive layers")
        if self.cells is not None and len(self.cells) != layers:
            raise ValueError("captured paths need exactly one cached cell per layer")

    def for_arm(self, arm: Arm) -> Score:
        """Score of the arm with this archived name."""
        return self.scores[ARM_ORDER.index(arm)]


@dataclass(frozen=True, slots=True, eq=False)
class Control:
    """Pinned and fully pinned scores, first unordered divergence slot, and the positive-control effect.

    Both scores carry per-layer traces or neither does.
    """

    pinned: Score
    full: Score
    first: int | None
    layer: int
    slot: int
    change: float

    def __post_init__(self) -> None:
        if self.first is not None and self.first < 0:
            raise ValueError("first must be nonnegative")
        if (self.pinned.output is None) != (self.full.output is None):
            raise ValueError("pinned and full must both carry or both omit the trace")
        if self.layer < 0 or self.slot < 0 or not 0.0 < self.change < float("inf"):
            raise ValueError("control needs nonnegative coordinates and a positive finite change")


def _require(names: Sequence[str], conds: Sequence[Tensor]) -> None:
    """Raise unless every condition holds; flags are gathered on one device for a single readback."""
    bad = (~torch.stack([c.reshape(()).to(conds[0].device) for c in conds])).tolist()
    failed = [n for n, b in zip(names, bad, strict=True) if b]
    if failed:
        raise ValueError("check failed: " + ", ".join(failed))


def _same(x: Tensor, y: Tensor) -> Tensor:
    if x.shape != y.shape:
        raise ValueError("shape mismatch")
    return (x == y).all()


def _ids(routes: Sequence[Route]) -> Tensor:
    return torch.stack([r.indices[0] for r in routes])


def _weights(routes: Sequence[Route]) -> Tensor:
    return torch.stack([r.weights[0] for r in routes])


def _first(applied: Tensor, native: Tensor) -> Tensor:
    """First slot below T-1 where an unordered top-2 set differs in any layer, else T-1; shape (K,)."""
    diff = (applied.sort(dim=-1).values != native.sort(dim=-1).values).any(dim=-1).any(dim=1)[..., :-1]
    return torch.where(diff.any(dim=-1), diff.to(torch.int64).argmax(dim=-1), diff.shape[-1])


def _prefix_equal(x: Tensor, y: Tensor, first: Tensor) -> Tensor:
    before = torch.arange(x.shape[-1], device=first.device).unsqueeze(0) < first.unsqueeze(-1)
    return ((x == y).to(first.device) | ~before).all(dim=-1)


def _router(model: ProGen3, layer: int) -> LearnedRouter:
    module = model.get_submodule(f"model.layers.{layer}.block_sparse_moe.router")
    if not isinstance(module, LearnedRouter):
        raise TypeError("expected a learned router")
    return module


def _guard(fp32_model: ProGen3, bf16_model: ProGen3, synthetic: bool) -> None:
    """Equal configuration and device; BF16 needs hardware unless synthetic (both float32 on CPU)."""
    fp32_param, bf16_param = next(fp32_model.parameters()), next(bf16_model.parameters())
    fp32_shapes = tuple(p.shape for p in fp32_model.parameters())
    bf16_shapes = tuple(p.shape for p in bf16_model.parameters())
    if fp32_model.config != bf16_model.config or fp32_shapes != bf16_shapes:
        raise ValueError("fp32_model and bf16_model must share one configuration")
    device = fp32_param.device
    if device != bf16_param.device:
        raise ValueError("fp32_model and bf16_model must share a device")
    if synthetic:
        if device.type != "cpu" or fp32_param.dtype != torch.float32 or bf16_param.dtype != torch.float32:
            raise ValueError("synthetic evaluation needs float32 models on CPU")
        return
    if device.type == "cpu":
        raise RuntimeError("BF16 paths require accelerator hardware: pending_hardware_verification")
    if fp32_param.dtype != torch.float32 or bf16_param.dtype != torch.bfloat16:
        raise ValueError("fp32_model must be float32 and bf16_model bfloat16")


@dataclass(frozen=True, slots=True, eq=False)
class _Replay:
    """Replayed score with its executed routes, so the score alone can drop its per-layer trace."""

    score: Score
    routes: tuple[Route, ...]


def _replay(
    model: ProGen3,
    sequence: str,
    direction: Direction,
    donor: Score,
    mode: Mode,
    *,
    fp32_router: bool,
    capture: bool,
) -> _Replay:
    ov = overrides(donor.require_output().routes, mode=mode)
    result = score(model, sequence, direction, replay=ov, fp32_router=fp32_router, capture=True)
    return _Replay(result if capture else result.without_capture(), result.require_output().routes)


def _cell(cells: Sequence[Cached], key: str) -> tuple[Tensor, Tensor]:
    return (
        torch.stack([c.cells[key].indices for c in cells]),
        torch.stack([c.cells[key].weights for c in cells]),
    )


def precision_paths(
    fp32_model: ProGen3,
    bf16_model: ProGen3,
    sequence: str,
    direction: Direction,
    *,
    synthetic: bool = False,
    capture: bool = False,
) -> Paths:
    """Scores in ARM_ORDER, selected by archived arm name with Paths.for_arm.
    Real runs pair a float32 model with a bfloat16 model, synthetic runs use two float32 models on CPU.
    Replay arms take the donor's expert ids, and the donor-weight arms also take its gate weights.
    Per-layer traces and cached cells are returned only when `capture` is true."""
    _guard(fp32_model, bf16_model, synthetic)
    with torch.inference_mode():
        fp32_native = score(fp32_model, sequence, direction, capture=True)
        bf16_native = score(bf16_model, sequence, direction, capture=True)
        bf16_protected = score(bf16_model, sequence, direction, fp32_router=True, capture=True)
        fp32_with_bf16_ids = _replay(
            fp32_model, sequence, direction, bf16_native, _RECOMPUTE, fp32_router=False, capture=capture
        )
        bf16_with_fp32_ids = _replay(
            bf16_model, sequence, direction, fp32_native, _RECOMPUTE, fp32_router=False, capture=capture
        )
        bf16_protected_with_fp32_ids = _replay(
            bf16_model, sequence, direction, fp32_native, _RECOMPUTE, fp32_router=True, capture=capture
        )
        bf16_with_fp32_ids_and_weights = _replay(
            bf16_model, sequence, direction, fp32_native, _DONOR, fp32_router=False, capture=capture
        )
        fp32_with_bf16_ids_and_weights = _replay(
            fp32_model, sequence, direction, bf16_native, _DONOR, fp32_router=False, capture=capture
        )
        natives = (fp32_native, bf16_native, bf16_protected)
        replayed = (fp32_with_bf16_ids, bf16_with_fp32_ids, bf16_protected_with_fp32_ids)
        weighted = (bf16_with_fp32_ids_and_weights, fp32_with_bf16_ids_and_weights)
        fp32_routes, bf16_routes = fp32_native.require_output().routes, bf16_native.require_output().routes
        fp32_ids, fp32_weights = _ids(fp32_routes), _weights(fp32_routes)
        bf16_ids, bf16_weights = _ids(bf16_routes), _weights(bf16_routes)
        applied = torch.stack([_ids(r.routes) for r in (*replayed, *weighted)])
        donors = torch.stack([bf16_ids, fp32_ids, fp32_ids, fp32_ids, bf16_ids])
        bf16_applied_weights = _weights(bf16_with_fp32_ids_and_weights.routes)
        fp32_applied_weights = _weights(fp32_with_bf16_ids_and_weights.routes)
        first = _first(
            torch.stack([_ids(r.routes) for r in replayed]),
            torch.stack([_ids(s.require_output().routes) for s in natives]),
        )
        prefix = _prefix_equal(
            torch.stack([r.score.ll for r in replayed]), torch.stack([s.ll for s in natives]), first
        )
        fp32_dtype = next(fp32_model.parameters()).dtype
        bf16_dtype = next(bf16_model.parameters()).dtype
        ref0 = bf16_protected.require_output().routes[0]
        replay0 = bf16_protected_with_fp32_ids.routes[0]
        keep = (ref0.indices[0].sort(dim=-1).values == replay0.indices[0].sort(dim=-1).values).all(dim=-1)
        aligned = torch.where(
            ref0.indices[0, :, :1] == replay0.indices[0, :, :1], ref0.weights[0], ref0.weights[0].flip(-1)
        )
        names = [
            "donor ids", "donor weights C", "donor weights B", "B/A prefix", "C/D prefix", "Cf/E prefix"
        ]
        conds = [
            _same(applied, donors),
            _same(bf16_applied_weights, fp32_weights.to(bf16_dtype).to(bf16_applied_weights.dtype)),
            _same(fp32_applied_weights, bf16_weights.to(fp32_dtype).to(fp32_applied_weights.dtype)),
            *prefix.unbind(),
        ]
        _require(
            [*names, "layer-0 weight alignment"],
            [*conds, ((aligned == replay0.weights[0]) | ~keep.unsqueeze(-1)).all() & keep.any()],
        )
        layers = fp32_ids.shape[0]
        fp32_states = fp32_native.require_output().pre_downcast
        bf16_states = bf16_native.require_output().pre_downcast
        width = fp32_states[0].shape[-1]
        cells = tuple(
            cached(
                _router(bf16_model, i),
                fp32_states[i].reshape(-1, width).to(torch.float32),
                bf16_states[i].reshape(-1, width).to(torch.float32),
                synthetic=synthetic,
            )
            for i in range(layers)
        )
        ai, aw = _cell(cells, "A/G_F")
        bi, bw = _cell(cells, "D/G_Bq")
        gi, gw = _cell(cells, "D/G_F")
        ok_a = (ai == fp32_ids).all(dim=-1).all(dim=-1) & (aw == fp32_weights).all(dim=-1).all(dim=-1)
        ok_b = (bi == bf16_ids).all(dim=-1).all(dim=-1) & (bw == bf16_weights).all(dim=-1).all(dim=-1)
        ok_g = (gi[0] == ref0.indices[0]).all() & (gw[0].to(bf16_dtype) == ref0.weights[0]).all()
        counts: list[int] = torch.stack([ok_a.sum(), ok_b.sum(), ok_g.to(torch.int64)]).tolist()
    if counts != [layers, layers, 1]:
        raise ValueError(f"cached anchors {counts} differ from {[layers, layers, 1]}")
    if not capture:
        fp32_native, bf16_native, bf16_protected = (s.without_capture() for s in natives)
    scores = (
        fp32_native,
        fp32_with_bf16_ids.score,
        bf16_with_fp32_ids.score,
        bf16_native,
        bf16_protected,
        bf16_protected_with_fp32_ids.score,
        bf16_with_fp32_ids_and_weights.score,
        fp32_with_bf16_ids_and_weights.score,
    )
    anchors = (counts[0], counts[1], counts[2])
    return Paths(scores, cells if capture else None, anchors, synthetic)


def prefix_control(
    model: ProGen3,
    sequence: str,
    direction: Direction,
    site: int,
    reference: Score,
    *,
    fp32_router: bool = False,
    coordinates: Sequence[tuple[int, int]] = ((0, 95), (5, 95), (11, 95), (16, 95), (0, 35), (5, 35)),
    capture: bool = False,
) -> Control:
    """Pin reference ids at slots < token, compare with full pinning, and check a one-id change.
    The reference comes from `score(..., capture=True)` even if the returned scores are compact."""
    token = layout(sequence, direction, site).token
    trace = reference.require_output()
    routes = trace.routes
    ref = _ids(routes)
    layers, length = ref.shape[0], ref.shape[1]
    if token is None:
        raise ValueError("site must select a held-out token")
    if not coordinates or any(not (0 <= i < layers and 0 <= s < length - 1) for i, s in coordinates):
        raise ValueError("coordinates must be nonempty and inside the layer and predictive slot range")
    if trace.normalized[0].dtype != torch.float32:
        raise ValueError("reference must be a float32 path")
    with torch.inference_mode():
        pinned = score(
            model, sequence, direction, site, replay=overrides(routes, pin=token),
            fp32_router=fp32_router, capture=True,
        )
        full = score(
            model, sequence, direction, site, replay=overrides(routes),
            fp32_router=fp32_router, capture=True,
        )
        ap = _ids(pinned.require_output().routes)
        an = _ids_native(pinned.require_output().routes)
        af = _ids(full.require_output().routes)
        stop = _first(ap.unsqueeze(0), af.unsqueeze(0))
        _require(
            ["pinned ids", "unmasked native", "full ids", "first not before token", "pinned prefix"],
            [
                _same(ap[:, :token], ref[:, :token]),
                _same(ap[:, token:], an[:, token:]),
                _same(af, ref),
                (stop >= token).all(),
                _prefix_equal(pinned.ll.unsqueeze(0), full.ll.unsqueeze(0), stop).all(),
            ],
        )
        first = int(stop[0].item())
        if not capture:
            pinned, full = pinned.without_capture(), full.without_capture()
        logits = torch.stack(
            [
                torch.nn.functional.linear(n[0], _router(model, i).layer.weight.to(torch.float32))
                for i, n in enumerate(trace.normalized)
            ]
        )
        for layer, slot in coordinates:
            ids = change_one(ref, logits, layer, slot)
            probe_ov = {i: replace(o, indices=ids[i].unsqueeze(0)) for i, o in overrides(routes).items()}
            probe = score(
                model, sequence, direction, site, replay=probe_ov, fp32_router=fp32_router, capture=True
            )
            applied = _ids(probe.require_output().routes)
            changed = (applied.sort(dim=-1).values != ref.sort(dim=-1).values).any(dim=-1)
            target = torch.zeros_like(changed)
            target[layer, slot] = True
            _require(
                ["applied changed ids", "single set change", "pre-slot ll"],
                [_same(applied, ids), _same(changed, target), _same(probe.ll[:slot], full.ll[:slot])],
            )
            size = float((full.ll[slot:] - probe.ll[slot:]).abs().max().item())
            if size > 0.0:
                return Control(pinned, full, None if first == length - 1 else first, layer, slot, size)
    raise RuntimeError("no positive control among the given coordinates")


def _ids_native(routes: Sequence[Route]) -> Tensor:
    return torch.stack([r.native_indices[0] for r in routes])
