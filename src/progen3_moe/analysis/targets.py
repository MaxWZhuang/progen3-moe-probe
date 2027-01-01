"""Target-level likelihood terms, route-flip support and flip-event rank AUC on fixed target coordinates."""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from ..metrics import FACTORIAL_COLUMNS, factorial, telescope
from ..resampling import rounded_sum
from ..types import FloatArray, IntArray
from .sensitivity import TokenAUC, token_auc

BoolArray = NDArray[np.bool_]
Margins = NDArray[np.float32]

TARGET_ARMS: Final = ("A_32", "B_num", "C_num", "D_16", "E_fix")
TERMS: Final = (
    *FACTORIAL_COLUMNS,
    "t1_protection",
    "t2_residual_drift_and_weight_gap",
    "t3_fixed_route_bf16_noise",
)
_TARGETS = 191
_SLOTS = 192
_CLOSURE = 1e-12


@dataclass(frozen=True, slots=True, eq=False)
class TargetMeans:
    """Variant means of the eight terms for each total, each of shape (8,) float64."""

    full_raw: FloatArray
    full_WT: FloatArray
    full_centered: FloatArray
    post_raw: FloatArray
    post_WT: FloatArray
    post_centered: FloatArray
    prefix_raw: FloatArray

    def __post_init__(self) -> None:
        means = (self.full_raw, self.full_WT, self.full_centered, self.post_raw)
        for mean in (*means, self.post_WT, self.post_centered, self.prefix_raw):
            _check("term means", mean, np.float64, (len(TERMS),))


@dataclass(frozen=True, slots=True)
class RouteSupport:
    """Counts of post-divergence targets and directional units with and without route flips."""

    targets: int
    clean_targets: int
    total_flips: int
    flips_post: int
    units_with_changed_prefix: int
    units_fully_clean: int

    def __post_init__(self) -> None:
        counts = (self.targets, self.clean_targets, self.total_flips, self.flips_post)
        if min((*counts, self.units_with_changed_prefix, self.units_fully_clean)) < 0:
            raise ValueError("counts must be nonnegative")
        if self.clean_targets > self.targets or self.flips_post > self.total_flips:
            raise ValueError("subset counts must not exceed their totals")


@dataclass(frozen=True, slots=True)
class EventAUC:
    """Rank AUC of the negated minimum flipped-layer margin against harm at flip events."""

    event: str
    population: str
    source: str
    sites: int
    stats: TokenAUC

    def __post_init__(self) -> None:
        if self.sites < 1:
            raise ValueError("sites must be positive")


def _check(name: str, x: NDArray[np.generic], dtype: type[np.generic], shape: tuple[int, ...]) -> None:
    if x.dtype != np.dtype(dtype) or x.shape != shape:
        raise ValueError(f"{name} must have dtype {np.dtype(dtype)} and shape {shape}")


def _finite(name: str, x: NDArray[np.floating]) -> None:
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")


def _close(name: str, a: FloatArray, b: FloatArray) -> None:
    if not (np.abs(a - b) < _CLOSURE).all():
        raise ValueError(f"{name} deviates by 1e-12 or more from its reconstruction")


def _check_slots(slots: IntArray) -> int:
    if slots.ndim != 2 or slots.shape[1] != 2 or slots.shape[0] < 1 or slots.dtype != np.int64:
        raise ValueError("slots must be a nonempty int64 array of shape (n, 2)")
    if slots.min() < 2 or slots.max() > _TARGETS - 2 or (slots.sum(axis=1) != _TARGETS).any():
        raise ValueError("slots must lie in 2..189 with pair sum 191")
    return int(slots.shape[0])


def _check_flips(flips: BoolArray, n: int) -> None:
    typed = flips.dtype == np.bool_ and flips.ndim == 4 and flips.shape[2] >= 1
    if not typed or flips.shape[0] != n or flips.shape[1] != 2 or flips.shape[3] != _SLOTS:
        raise ValueError("flips must be a boolean array of shape (n, 2, layers, 192)")


def _directional(x: FloatArray) -> FloatArray:
    """Sum targets within each direction, average the two directions, return shape (n, 5)."""
    totals: FloatArray = x.sum(axis=-1)
    averaged: FloatArray = totals.mean(axis=-1)
    return averaged.T


def _means(x: FloatArray) -> FloatArray:
    """Row means of the eight terms of LL arms A..E, each rounded once from the exact row sums."""
    k = len(FACTORIAL_COLUMNS)
    terms = np.empty((x.shape[0], len(TERMS)), dtype=np.float64)
    terms[:, :k] = factorial(x[:, :4])
    terms[:, k:] = telescope(x[:, [0, 2, 4, 3]])[:, :3][:, ::-1]
    return np.asarray(rounded_sum(terms.T) / x.shape[0], dtype=np.float64)


def target_means(
    ll: FloatArray,
    wt: FloatArray,
    slots: IntArray,
    raw: FloatArray,
    reference: FloatArray,
    centered: FloatArray,
) -> TargetMeans:
    """Term means of full and post-divergence directional LL totals, with the direct target kept in post.

    Post is t >= slots - 1 and prefix targets must equal WT exactly. Supplied raw, reference and
    centered totals must match their reconstruction within 1e-12. Prefix is full minus post.
    """
    n = _check_slots(slots)
    _check("ll", ll, np.float64, (len(TARGET_ARMS), n, 2, _TARGETS))
    _check("wt", wt, np.float64, (len(TARGET_ARMS), 2, _TARGETS))
    _check("raw", raw, np.float64, (n, len(TARGET_ARMS)))
    _check("reference", reference, np.float64, (len(TARGET_ARMS),))
    _check("centered", centered, np.float64, (n, len(TARGET_ARMS)))
    for name, x in (("ll", ll), ("wt", wt), ("raw", raw), ("reference", reference), ("centered", centered)):
        _finite(name, x)
    post = np.arange(_TARGETS) >= slots[..., None] - 1
    wt_view = wt[:, None]
    if not ((ll == wt_view) | post).all():
        raise ValueError("prefix targets must equal WT exactly")
    shifted = ll - wt_view
    full = _directional(ll)
    post_raw = _directional(np.where(post, ll, 0.0))
    post_wt = _directional(np.where(post, wt_view, 0.0))
    post_centered = _directional(np.where(post, shifted, 0.0))
    wt_total: FloatArray = wt.sum(axis=-1)
    _close("raw", full, raw)
    _close("reference", np.asarray(wt_total.mean(axis=-1), dtype=np.float64), reference)
    _close("centered", _directional(shifted), centered)
    _close("post centered", post_centered, centered)
    _close("post difference", post_raw - post_wt, post_centered)
    return TargetMeans(
        full_raw=_means(raw),
        full_WT=_means(np.broadcast_to(reference, (n, len(TARGET_ARMS)))),
        full_centered=_means(centered),
        post_raw=_means(post_raw),
        post_WT=_means(post_wt),
        post_centered=_means(post_centered),
        prefix_raw=_means(full - post_raw),
    )


def route_support(flips: BoolArray, slots: IntArray) -> RouteSupport:
    """Flip counts over slots 0..191 and post slots slots..190, with clean prefixes inclusive of t."""
    n = _check_slots(slots)
    _check_flips(flips, n)
    t = np.arange(_SLOTS)
    after = (t >= slots[..., None]) & (t < _TARGETS)
    here = np.count_nonzero(flips, axis=2)
    touched = here > 0
    clean = ~np.logical_or.accumulate(touched, axis=-1)
    return RouteSupport(
        targets=int((_TARGETS - slots).sum()),
        clean_targets=int(np.count_nonzero(clean & after)),
        total_flips=int(here.sum()),
        flips_post=int(here[after].sum()),
        units_with_changed_prefix=int(np.count_nonzero((touched & (t < slots[..., None])).any(axis=-1))),
        units_fully_clean=int(np.count_nonzero(~touched.any(axis=-1))),
    )


def _negative_min(
    flipped: BoolArray, margins: Margins, rows: IntArray, directions: IntArray, targets: IntArray
) -> FloatArray:
    """Negated minimum over flipped layers of the margins at each event coordinate, as float64."""
    selected = margins[rows, directions, :, targets]
    _finite("flipped-layer margins", selected[flipped])
    worst = np.where(flipped, selected, np.float32(np.inf)).min(axis=1)
    score: FloatArray = -worst.astype(np.float64)
    return score


def _auc(
    event: str, population: str, source: str, sites: IntArray, harmful: BoolArray, score: FloatArray
) -> EventAUC:
    return EventAUC(event, population, source, int(np.unique(sites).size), token_auc(harmful, score))


def event_aucs(
    flips: BoolArray,
    slots: IntArray,
    positions: IntArray,
    harm: FloatArray,
    runtime: Margins,
    baseline: Margins,
    cohort: IntArray,
) -> tuple[EventAUC, ...]:
    """AUC of -min margin over flipped layers for harm > 0 at post flip queries, once per query.

    Events are the first post flipped query per direction ("first") and all of them ("all"). Rows are
    runtime on all events, runtime on cohort events and baseline at the same coordinates and layers.
    """
    n = _check_slots(slots)
    _check_flips(flips, n)
    _check("positions", positions, np.int64, (n,))
    _check("harm", harm, np.float64, (n, 2, _TARGETS))
    _finite("harm", harm)
    if cohort.ndim != 1 or cohort.dtype != np.int64 or cohort.size < 1:
        raise ValueError("cohort must be a nonempty int64 vector")
    if cohort.min() < 0 or cohort.max() >= n or np.unique(cohort).size != cohort.size:
        raise ValueError("cohort must hold distinct row indices within range")
    _check("runtime", runtime, np.float32, flips.shape)
    _check("baseline", baseline, np.float32, (int(cohort.size), *flips.shape[1:]))
    cohort_row = np.full(n, -1, dtype=np.int64)
    cohort_row[cohort] = np.arange(cohort.size, dtype=np.int64)
    queries = flips[..., :_TARGETS].any(axis=2) & (np.arange(_TARGETS) >= slots[..., None])
    first: BoolArray = queries & (np.cumsum(queries, axis=-1) == 1)
    out: list[EventAUC] = []
    for name, event in (("first", first), ("all", queries)):
        rows, directions, targets = (c.astype(np.int64, copy=False) for c in np.nonzero(event))
        flipped = flips[rows, directions, :, targets]
        harmful = harm[rows, directions, targets] > 0.0
        score = _negative_min(flipped, runtime, rows, directions, targets)
        member = cohort_row[rows] >= 0
        base = _negative_min(
            flipped[member], baseline, cohort_row[rows][member], directions[member], targets[member]
        )
        site = positions[rows]
        out.append(_auc(name, "full", "D_16", site, harmful, score))
        out.append(_auc(name, "cohort739", "D_16", site[member], harmful[member], score[member]))
        out.append(_auc(name, "cohort739", "A_32", site[member], harmful[member], base))
    return tuple(out)
