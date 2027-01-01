"""Contextual routing replay and layer-band decomposition of log-likelihood effects."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from progen3_moe.model import ProGen3
from progen3_moe.routing import Mode, Override, Route, overrides
from progen3_moe.scoring import Score, layout, score
from progen3_moe.types import Direction

_EXPERTS = 8
_DEPTH = 17
_BANDS: tuple[Sequence[int] | None, ...] = (
    tuple(range(5)), tuple(range(5, 12)), tuple(range(12, 17)), tuple(range(12)), None,
)
_CHECKS = (
    "override mask", "donor sites", "donor weights", "non-applied sites",
    "prefix before first", "likelihood before first", "through token", "first at or before token",
)


@dataclass(frozen=True, slots=True, eq=False)
class Contrast:
    """Always retains `native` and `replay` scores, `delta = native.total - replay.total`,
    first effective query and change counts. Both scores keep full traces only on request.
    """

    native: Score
    replay: Score
    delta: float
    first: int | None
    set_changes: int
    weight_changes: int

    def __post_init__(self) -> None:
        if (self.first is not None and self.first < 0) or self.set_changes < 0 or self.weight_changes < 0:
            raise ValueError("first and change counts must be nonnegative")
        if (self.native.output is None) != (self.replay.output is None):
            raise ValueError("native and replay must both carry or both omit the trace")


@dataclass(frozen=True, slots=True)
class Bands:
    """Independent band effects `native - replay` for [0,5), [5,12), [12,17), [0,12) and full, with telescoped steps."""

    early: float
    middle: float
    late: float
    cumulative: float
    total: float
    sequential: tuple[float, float, float]
    closure: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.closure < 1e-12:
            raise ValueError("closure must satisfy 0 <= closure < 1e-12")


def _scatter(idx: Tensor, w: Tensor) -> Tensor:
    """Expert-indexed weight vectors in float64: `w` placed at `idx` along the last axis of zeros."""
    out = torch.zeros((*idx.shape[:-1], _EXPERTS), dtype=torch.float64, device=idx.device)
    return out.scatter(-1, idx, w.to(torch.float64))


def _same_set(a: Tensor, b: Tensor) -> Tensor:
    """Unordered equality of top-2 id pairs over the leading axes."""
    return (a.sort(dim=-1).values == b.sort(dim=-1).values).all(dim=-1)


def _stack(routes: Sequence[Route]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per-layer stacks `[layers, seq, 2]` of executed ids and weights, replay-local native ids and weights."""
    return (
        torch.stack([r.indices[0] for r in routes]),
        torch.stack([r.weights[0] for r in routes]),
        torch.stack([r.native_indices[0] for r in routes]),
        torch.stack([r.native_weights[0] for r in routes]),
    )


def _base(
    model: ProGen3, donor: str, observed: str, site: int, direction: Direction
) -> tuple[Score, tuple[Route, ...], int]:
    """Validate the one-site pair and return the observed score, donor routes and held-out token index."""
    n = len(donor)
    if n == 0 or len(observed) != n or not 1 <= site <= n:
        raise ValueError("donor and observed must share a positive length containing the site")
    if donor[: site - 1] != observed[: site - 1] or donor[site:] != observed[site:]:
        raise ValueError("donor and observed may differ only at the site")
    token = layout(observed, direction, site).token
    if token is None:
        raise ValueError("site must select a token")
    return (
        score(model, observed, direction, site, capture=True),
        score(model, donor, direction, site, capture=True).require_output().routes,
        token,
    )


def _verify(
    native: Score,
    donor_routes: tuple[Route, ...],
    replay: Score,
    ov: Mapping[int, Override],
    mode: Mode,
    token: int,
) -> Contrast:
    """Exact replay semantics: donor ids and weights where applied, native elsewhere, identity before the first effect."""
    native_trace = native.require_output()
    replay_trace = replay.require_output()
    ri, rw, rni, rnw = _stack(replay_trace.routes)
    bi, bw, _, _ = _stack(native_trace.routes)
    di, dw, _, _ = _stack(donor_routes)
    depth, length = ri.shape[0], ri.shape[1]
    dev = ri.device
    pos = torch.arange(length, device=dev)
    member = torch.tensor([k in ov for k in range(depth)], device=dev)
    expected = member[:, None] & (pos != token)[None, :]
    off = torch.zeros(length, dtype=torch.bool, device=dev)
    mask = torch.stack([ov[k].mask[0].to(dev) if k in ov else off for k in range(depth)])

    rs, rns = _scatter(ri, rw), _scatter(rni, rnw)
    applied = mask & ~_same_set(di, rni) if mode == "flipped_only_donor_weights" else mask
    set_bad = applied & ~(ri == di).all(dim=-1)
    w_bad = applied & (rs != _scatter(di, dw)).any(dim=-1) if mode != "recompute_softmax" else torch.zeros_like(applied)
    idle_bad = ~applied & ~((ri == rni).all(dim=-1) & (rs == rns).all(dim=-1))

    set_chg = ~_same_set(ri, rni)
    wt_chg = ~set_chg & (rs != rns).any(dim=-1)
    eff = (set_chg | wt_chg) if mode == "all_site_donor_weights" else set_chg
    first = torch.where(eff.any(dim=0), pos, length).min()

    same = (
        (native_trace.logits == replay_trace.logits).all(dim=-1)[0]
        & (native_trace.hidden == replay_trace.hidden).all(dim=-1)[0]
        & (_same_set(bi, ri) & (_scatter(bi, bw) == rs).all(dim=-1)).all(dim=0)
    )
    ll_same = (native.ll == replay.ll).to(dev)
    lpos = pos[: ll_same.shape[0]]
    checks = (
        (mask != expected).any(),
        set_bad.any(),
        w_bad.any(),
        idle_bad.any(),
        (~same & (pos < first)).any(),
        (~ll_same & (lpos < first)).any(),
        (~same & (pos <= token)).any() | (~ll_same & (lpos <= token)).any(),
        first <= token,
        first,
        set_chg.sum(),
        wt_chg.sum(),
    )
    values: list[int] = torch.stack([c.to(torch.int64) for c in checks]).tolist()
    failed = [name for name, bad in zip(_CHECKS, values, strict=False) if bad]
    if failed:
        raise ValueError(f"replay deviates: {', '.join(failed)}")
    return Contrast(
        native, replay, native.total - replay.total, None if values[8] == length else values[8], values[9], values[10]
    )


def _replayed(
    model: ProGen3,
    observed: str,
    site: int,
    direction: Direction,
    base: tuple[Score, tuple[Route, ...], int],
    mode: Mode,
    layers: Sequence[int] | None,
    *,
    capture: bool = False,
) -> Contrast:
    native, donor_routes, token = base
    ov = overrides(donor_routes, exclude=token, layers=layers, mode=mode)
    replay = score(model, observed, direction, site, replay=ov, capture=True)
    contrast = _verify(native, donor_routes, replay, ov, mode, token)
    if capture:
        return contrast
    return replace(contrast, native=native.without_capture(), replay=replay.without_capture())


def contextual(
    model: ProGen3,
    donor: str,
    observed: str,
    site: int,
    direction: Direction,
    *,
    mode: Mode = "recompute_softmax",
    layers: Sequence[int] | None = None,
    capture: bool = False,
) -> Contrast:
    """Replay donor routing at every site but the held-out token on `layers`; verify and contrast totals.

    The returned scores keep their per-layer traces only when `capture` is true.
    """
    base = _base(model, donor, observed, site, direction)
    return _replayed(model, observed, site, direction, base, mode, layers, capture=capture)


def band_effects(model: ProGen3, donor: str, observed: str, site: int, direction: Direction) -> Bands:
    """Band effects `native - replay` and the telescope `(D-E, E-C, C-F)` with closure `|sum - total|`."""
    base = _base(model, donor, observed, site, direction)
    if len(base[1]) != _DEPTH:
        raise ValueError("band effects require exactly 17 layers")
    early, middle, late, cumulative, full = (
        _replayed(model, observed, site, direction, base, "recompute_softmax", band) for band in _BANDS
    )
    sequential = (
        base[0].total - early.replay.total,
        early.replay.total - cumulative.replay.total,
        cumulative.replay.total - full.replay.total,
    )
    closure = abs(sum(sequential) - full.delta)
    return Bands(early.delta, middle.delta, late.delta, cumulative.delta, full.delta, sequential, closure)
