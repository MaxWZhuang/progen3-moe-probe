"""Dense pairwise concordance contrasts and prefix-change cancellation with site resampling."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ..metrics import rank_auc
from ..resampling import _group_center, multiplicities, weighted_spearman
from ..types import Draws, FloatArray, IntArray
from .confounds import Estimate, _class_histogram, summarize

_BASES = (
    ("A_32", "C_ctx_32", "C_ctx_fixedW_32"),
    ("D_16", "C_ctx_16", "C_ctx_fixedW_16"),
)
_COLUMNS = tuple(name for base in _BASES for name in base)
_TERMS = ("U_recomp", "U_fixed", "dW_weight")
_SITES = 16
_PER_SITE = 10
_ZONE_SHARES = (("switch", 35 / 152), ("other_G", 107 / 152), ("HVR", 10 / 152))


@dataclass(frozen=True, slots=True, eq=False)
class Dense:
    """Eligible pair counts per site (first-appearance order), equal-site estimates and raw site terms."""

    pairs: IntArray
    estimates: Mapping[str, Estimate]
    by_site: Mapping[str, FloatArray] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Regional:
    """Zone means of a site term and its estimate under fixed zone target shares."""

    switch: float
    other_g: float
    hvr: float
    weighted: Estimate


@dataclass(frozen=True, slots=True)
class Agreement:
    """Raw and within-site-centered Spearman, Pearson, RMS and MAE, and RMS of within-site error gaps."""

    rho: float
    r: float
    rms: float
    mae: float
    site_rho: float
    site_r: float
    site_rms: float
    site_mae: float
    pair_rms: float


@dataclass(frozen=True, slots=True)
class Prefix:
    """Event count, supported sites, pooled net and gross harm, and 1 - |net| / gross."""

    n: int
    supported_sites: int
    net: float
    gross: float
    cancellation: Estimate


@dataclass(frozen=True, slots=True)
class HarmCurve:
    """Class counts, distinct margin levels, and site-bootstrap AUROC and average precision."""

    positive: int
    negative: int
    levels: int
    auroc: Estimate | None
    average_precision: Estimate | None

    def __post_init__(self) -> None:
        if min(self.positive, self.negative, self.levels) < 0:
            raise ValueError("counts must be nonnegative")


@dataclass(frozen=True, slots=True)
class PrefixStratum:
    """Prefix summary and point AUROC per harm label for one group of events."""

    summary: Prefix
    aurocs: Mapping[str, float | None]


@dataclass(frozen=True, slots=True)
class PrefixDiagnostics:
    """Pooled prefix summary, pooled ranking curves per harm label, and strata by changed layers."""

    pooled: Prefix
    curves: Mapping[str, HarmCurve]
    strata: Mapping[str, PrefixStratum]


def _mean_estimate(v: FloatArray, weights: FloatArray) -> Estimate:
    """Mean of finite site values; replicates are weighted means over the same finite sites."""
    finite = np.isfinite(v)
    if not finite.any():
        return summarize(math.nan, np.full(weights.shape[0], np.nan))
    kept = weights[:, finite]
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = kept @ v[finite] / kept.sum(axis=1)
    return summarize(float(v[finite].mean()), reps)


def _validate_dense(
    scores: FloatArray, site: IntArray, y: FloatArray, sigma: FloatArray
) -> None:
    if site.ndim != 1 or site.shape[0] == 0 or not np.issubdtype(site.dtype, np.integer):
        raise ValueError("site must be a nonempty one-dimensional integer array")
    n = site.shape[0]
    if scores.shape != (n, len(_COLUMNS)) or y.shape != (n,) or sigma.shape != (n,):
        raise ValueError("scores, y and sigma must align with site")
    if not (np.isfinite(scores).all() and np.isfinite(y).all() and np.isfinite(sigma).all()):
        raise ValueError("scores, y and sigma must be finite")
    if not (sigma > 0).all():
        raise ValueError("sigma must be positive")


def dense_contrasts(
    scores: FloatArray,
    site: IntArray,
    y: FloatArray,
    sigma: FloatArray,
    draws: Draws,
    *,
    high_snr: bool = False,
) -> Dense:
    """Per-site concordance W with half credit for model ties, over pairs with |dy| > 2 hypot(sigma)."""
    _validate_dense(scores, site, y, sigma)
    levels, first, inverse = np.unique(site, return_index=True, return_inverse=True)
    if draws.ndim != 2 or draws.shape[1] != levels.size:
        raise ValueError("draws must have one column per distinct site")
    appear = np.argsort(first)
    weights = multiplicities(draws).astype(np.float64)[:, appear]

    rank = np.empty(levels.size, dtype=np.int64)
    rank[appear] = np.arange(levels.size)
    row = rank[inverse]
    order = np.argsort(row, kind="stable")
    sizes = np.bincount(row, minlength=levels.size)
    slot = np.arange(site.size) - (np.cumsum(sizes) - sizes)[row[order]]
    packed = np.zeros((levels.size, int(sizes.max())), dtype=np.int64)
    present = np.zeros(packed.shape, dtype=bool)
    packed[row[order], slot] = order
    present[row[order], slot] = True

    left, right = np.triu_indices(packed.shape[1], 1)
    gap = y[packed][:, left] - y[packed][:, right]
    cutoff = (2.0 if high_snr else 0.0) * np.hypot(sigma[packed][:, left], sigma[packed][:, right])
    keep = present[:, left] & present[:, right] & (np.abs(gap) > cutoff)
    sign = np.sign(scores[packed][:, left] - scores[packed][:, right]) * np.sign(gap)[..., None]
    total = np.where(keep[..., None], 0.5 + 0.5 * sign, 0.0).sum(axis=1)
    count = keep.sum(axis=1)
    w = np.full(total.shape, np.nan)
    np.divide(total, count[:, None], out=w, where=count[:, None] > 0)

    v: dict[str, FloatArray] = {name: w[:, j] for j, name in enumerate(_COLUMNS)}
    for base, recomputed, fixed in _BASES:
        v["U_recomp_" + base] = v[base] - v[recomputed]
        v["U_fixed_" + base] = v[base] - v[fixed]
        v["dW_weight_" + base] = v[fixed] - v[recomputed]
    for term in _TERMS:
        v["delta_" + term] = v[f"{term}_{_BASES[1][0]}"] - v[f"{term}_{_BASES[0][0]}"]
    estimates = {key: _mean_estimate(values, weights) for key, values in v.items()}
    return Dense(count.astype(np.int64), estimates, MappingProxyType(v))


def regional_contrasts(
    result: Dense, positions: IntArray, zones: Sequence[str], draws: Draws
) -> Mapping[str, Regional]:
    """Zone means and share-weighted estimates of raw site terms, with scale = zone share / zone count."""
    labels = np.asarray(zones)
    if positions.shape != (_SITES,) or np.unique(positions).size != _SITES or labels.shape != (_SITES,):
        raise ValueError("positions and zones must describe 16 distinct positions")
    if draws.ndim != 2 or draws.shape[1] != _SITES:
        raise ValueError("draws must have one column per position")
    if not result.by_site or result.pairs.shape != (_SITES,) or not (result.pairs > 0).all():
        raise ValueError("every position needs a positive pair count")
    if any(x.shape != (_SITES,) or not np.isfinite(x).all() for x in result.by_site.values()):
        raise ValueError("site terms must be finite with one value per position")
    masks = [labels == name for name, _ in _ZONE_SHARES]
    if any(not m.any() for m in masks) or sum(int(m.sum()) for m in masks) != _SITES:
        raise ValueError("zones must be switch, other_G and HVR, each present")
    scale = np.empty(_SITES)
    for mask, (_, share) in zip(masks, _ZONE_SHARES, strict=True):
        scale[mask] = share / mask.sum()
    weights = multiplicities(draws).astype(np.float64)[:, np.argsort(np.argsort(positions))]
    denominator = weights @ scale
    out: dict[str, Regional] = {}
    for name, x in result.by_site.items():
        # A strided dot accumulates in a different order, which changes rounding.
        x = np.ascontiguousarray(x)
        s, o, h = (float(x[m].mean()) for m in masks)
        out[name] = Regional(s, o, h, summarize(float(x @ scale), (weights @ (x * scale)) / denominator))
    return MappingProxyType(out)


def _metrics(x: FloatArray, y: FloatArray) -> tuple[float, float, float, float]:
    """Spearman and Pearson correlation, root-mean-square and mean absolute difference."""
    rho = float(weighted_spearman(x, y, np.ones((1, x.size), dtype=np.int64))[0])
    constant = x.min() == x.max() or y.min() == y.max()
    r = math.nan if constant else float(np.corrcoef(x, y)[0, 1])
    return rho, r, float(np.sqrt(np.mean((x - y) ** 2))), float(np.mean(np.abs(x - y)))


def score_agreement(
    x: FloatArray, y: FloatArray, site: IntArray, *, centering: Literal["exact", "row_mean"] = "exact"
) -> Agreement:
    """Agreement of x with y overall and about site means, over 16 sites of 10 rows each.
    "exact" rounds the exact group mean and residual once. "row_mean" replays the archived float64
    row-mean subtraction, with rows of 10 equal values set to zero.
    """
    if centering not in ("exact", "row_mean"):
        raise ValueError("centering must be 'exact' or 'row_mean'")
    n = _SITES * _PER_SITE
    if x.shape != (n,) or y.shape != (n,) or site.shape != (n,):
        raise ValueError("x, y and site must be vectors of length 160")
    if x.dtype != np.float64 or y.dtype != np.float64 or site.dtype != np.int64:
        raise ValueError("x and y must be float64 and site int64")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite")
    levels, first, inverse = np.unique(site, return_index=True, return_inverse=True)
    if levels.size != _SITES or not (np.bincount(inverse) == _PER_SITE).all():
        raise ValueError("site must define 16 groups of 10 rows")
    row = np.argsort(np.argsort(first))[inverse]
    idx = np.argsort(row, kind="stable").reshape(_SITES, _PER_SITE)

    def center(v: FloatArray) -> FloatArray:
        if centering == "exact":
            return _group_center(v, inverse)[1][idx].ravel()
        rows = v[idx]
        flat = rows == rows[:, :1]
        return np.where(flat.all(axis=1, keepdims=True), 0.0, rows - rows.mean(axis=1, keepdims=True)).ravel()

    xc, yc = center(x), center(y)
    err = (x - y)[idx]
    left, right = np.triu_indices(_PER_SITE, 1)
    # Contiguous copy, since an advanced-indexed array sums in column order and differs by one ULP.
    pair_rms = np.sqrt(np.mean(np.ascontiguousarray((err[:, left] - err[:, right]) ** 2)))
    return Agreement(*_metrics(x, y), *_metrics(xc, yc), float(pair_rms))


def _validate_prefix(
    indices: NDArray[np.uint8], reference: NDArray[np.uint8], harm: FloatArray, site: IntArray
) -> None:
    if harm.ndim != 3 or harm.shape[0] == 0 or harm.shape[1:] != (2, 191):
        raise ValueError("harm must have shape (N, 2, 191) with N > 0")
    if harm.dtype != np.float64 or not np.isfinite(harm).all():
        raise ValueError("harm must be finite float64")
    n = harm.shape[0]
    for ids in (indices, reference):
        if ids.shape != (n, 2, 17, 192, 2) or ids.dtype != np.uint8:
            raise ValueError("expert ids must be uint8 with shape (N, 2, 17, 192, 2)")
        if ids.max() >= 8 or (ids[..., 0] == ids[..., 1]).any():
            raise ValueError("expert ids must be distinct values in 0..7")
    if site.shape != (n,) or not np.issubdtype(site.dtype, np.integer):
        raise ValueError("site must be an integer vector aligned with harm")
    if site.min() < 1 or site.max() > 188:
        raise ValueError("site must lie in 1..188")


_MIN_CLASS = 25
_CUTS = (("0", 0.0), ("0.01", 0.01), ("0.05", 0.05))
_BANDS = (("early", slice(0, 5)), ("middle", slice(5, 12)), ("late", slice(12, 17)))


def _site_weights(site: IntArray, draws: Draws) -> tuple[IntArray, FloatArray]:
    """Sorted distinct sites and their bootstrap multiplicities."""
    levels = np.unique(site)
    if draws.ndim != 2 or draws.shape[1] != levels.size:
        raise ValueError("draws must have one column per distinct site")
    # Column-major layout fixes the BLAS summation order of the weighted sums.
    return levels, np.asfortranarray(multiplicities(draws), dtype=np.float64)


def _events(
    indices: NDArray[np.uint8], reference: NDArray[np.uint8], site: IntArray, first: bool
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.intp], NDArray[np.bool_]]:
    """Event coordinates (query, direction, position) and per-layer set changes of shape (N, 2, 17, 192)."""
    layer = (np.sort(indices, axis=-1) != np.sort(reference, axis=-1)).any(axis=4)
    start = np.stack((site + 1, 190 - site), axis=1)
    post = layer.any(axis=2)[:, :, :-1] & (np.arange(191) >= start[:, :, None])
    mask = post & (post.cumsum(axis=2) == 1) if first else post
    i, d, t = np.nonzero(mask)
    return i, d, t, layer


def _prefix_summary(group: NDArray[np.intp], y: FloatArray, weights: FloatArray) -> Prefix:
    """Grouped net and gross harm over the full site universe; 1 - |net| / gross is NaN at zero gross."""
    net = np.bincount(group, weights=y, minlength=weights.shape[1])
    gross = np.bincount(group, weights=np.abs(y), minlength=weights.shape[1])
    total = float(gross.sum())
    point = 1.0 - abs(float(net.sum())) / total if total > 0 else math.nan
    denominator = weights @ gross
    ratio = np.divide(
        np.abs(weights @ net), denominator, out=np.full(denominator.shape, np.nan), where=denominator > 0
    )
    return Prefix(
        int(y.size), int(np.unique(group).size), float(y.sum()), float(np.abs(y).sum()),
        summarize(point, 1.0 - ratio),
    )


def prefix_cancellation(
    indices: NDArray[np.uint8],
    reference: NDArray[np.uint8],
    harm: FloatArray,
    site: IntArray,
    draws: Draws,
    *,
    first: bool = True,
) -> Prefix:
    """Pooled 1 - |sum harm| / sum |harm| over queries whose unordered top-2 set changes after the site."""
    _validate_prefix(indices, reference, harm, site)
    levels, weights = _site_weights(site, draws)
    i, d, t, _ = _events(indices, reference, site, first)
    return _prefix_summary(np.searchsorted(levels, site[i]), harm[i, d, t], weights)


def _masked_ratio(numerator: FloatArray, denominator: FloatArray, defined: NDArray[np.bool_]) -> FloatArray:
    output: FloatArray = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=output, where=defined)
    return output


def _harm_curve(
    level: IntArray, m: int, positive: NDArray[np.bool_], group: NDArray[np.intp], weights: FloatArray
) -> HarmCurve:
    """Midrank AUROC and grouped average precision from site-weighted histograms over m score levels."""
    n_pos = int(positive.sum())
    n_neg = positive.size - n_pos
    if min(n_pos, n_neg) < _MIN_CLASS:
        return HarmCurve(n_pos, n_neg, m, None, None)
    counts = np.empty((weights.shape[0] + 1, group.size))
    counts[0] = 1.0
    counts[1:] = weights[:, group]
    pos = _class_histogram(counts, level, np.flatnonzero(positive), m)
    neg = _class_histogram(counts, level, np.flatnonzero(~positive), m)
    cum_pos = np.add.accumulate(pos, axis=1)
    cum_neg = np.add.accumulate(neg, axis=1)
    total_pos, total_neg = cum_pos[:, -1], cum_neg[:, -1]
    defined = (total_pos > 0) & (total_neg > 0)
    auroc = _masked_ratio(np.vecdot(neg, cum_pos - 0.5 * pos), total_pos * total_neg, defined)
    precision = cum_pos / np.maximum(1.0, cum_pos + cum_neg)
    average = _masked_ratio(np.vecdot(pos, precision), total_pos, defined)
    return HarmCurve(
        n_pos, n_neg, m, summarize(float(auroc[0]), auroc[1:]), summarize(float(average[0]), average[1:])
    )


def _point_auroc(score: FloatArray, positive: NDArray[np.bool_]) -> float | None:
    n_pos = int(positive.sum())
    if min(n_pos, positive.size - n_pos) < _MIN_CLASS:
        return None
    return rank_auc(score, positive)


def _stratum_masks(hits: NDArray[np.bool_]) -> tuple[tuple[str, NDArray[np.bool_]], ...]:
    """Event masks by changed layers (N, 17): one band only, several bands, one layer, several layers."""
    in_band = np.stack([hits[:, rows].any(axis=1) for _, rows in _BANDS], axis=1)
    bands = in_band.sum(axis=1)
    layers = hits.sum(axis=1)
    masks = [(name, in_band[:, k] & (bands == 1)) for k, (name, _) in enumerate(_BANDS)]
    masks += [("mixed", bands > 1), ("single_layer", layers == 1), ("multi_layer", layers > 1)]
    return tuple(masks)


def prefix_diagnostics(
    indices: NDArray[np.uint8],
    reference: NDArray[np.uint8],
    harm: FloatArray,
    site: IntArray,
    draws: Draws,
    margins: NDArray[np.float32],
    *,
    first: bool = True,
) -> PrefixDiagnostics:
    """Pooled summary, ranking of -min hit-layer margin against harm labels, and strata by changed layers."""
    _validate_prefix(indices, reference, harm, site)
    if margins.dtype != np.float32 or margins.shape != (harm.shape[0], 2, 17, 192):
        raise ValueError("margins must be float32 with shape (N, 2, 17, 192)")
    levels, weights = _site_weights(site, draws)
    i, d, t, layer = _events(indices, reference, site, first)
    hits = layer[i, d, :, t]
    event_margins = margins[i, d, :, t]
    if not (np.isfinite(event_margins) | ~hits).all():
        raise ValueError("margins must be finite on changed layers")
    score = (-np.where(hits, event_margins, np.float32(np.inf)).min(axis=1)).astype(np.float64)
    y = harm[i, d, t]
    labels: list[tuple[str, NDArray[np.bool_]]] = [(name, y > cut) for name, cut in _CUTS]
    if first:
        suffix_harm = np.cumsum(harm[..., ::-1], axis=-1)[..., ::-1]
        labels.append(("suffix_positive", suffix_harm[i, d, t] > 0))
    group = np.searchsorted(levels, site[i])
    distinct, inverse = np.unique(-score, return_inverse=True)
    level = inverse.reshape(-1).astype(np.int64)
    curves = {name: _harm_curve(level, distinct.size, pos, group, weights) for name, pos in labels}
    strata = {
        name: PrefixStratum(
            _prefix_summary(group[sel], y[sel], weights),
            MappingProxyType({label: _point_auroc(score[sel], pos[sel]) for label, pos in labels}),
        )
        for name, sel in _stratum_masks(hits)
    }
    return PrefixDiagnostics(
        _prefix_summary(group, y, weights), MappingProxyType(curves), MappingProxyType(strata)
    )
