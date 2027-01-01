"""Suffix-length regression, site-level corrections, paired rank shifts and grouped AUROC."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

import numpy as np
from numpy.typing import NDArray

from ..resampling import _group_center, multiplicities, weighted_correlations
from ..types import Draws, FloatArray, IntArray

_FOLDS = 5
_PINV_RCOND = 1e-15  # Retain the archived cutoff on well-conditioned Gram matrices.
_EPS = float(np.finfo(np.float64).eps)
_TINY = float(np.finfo(np.float64).tiny)
_Float = TypeVar("_Float", np.float32, np.float64)


@dataclass(frozen=True, slots=True)
class Estimate:
    """Point estimate, 2.5%/97.5% linear quantiles of finite replicates, and replicate counts."""

    estimate: float
    lo: float
    hi: float
    valid: int
    undefined: int

    def __post_init__(self) -> None:
        if self.valid < 0 or self.undefined < 0:
            raise ValueError("replicate counts must be nonnegative")
        if self.valid == 0 and not (np.isnan(self.lo) and np.isnan(self.hi)):
            raise ValueError("interval bounds are undefined without finite replicates")


@dataclass(frozen=True, slots=True)
class Slope:
    """Least-squares fit y = a + b L/100 (+ c z) with L the suffix length. r2 is NaN when var(y) = 0."""

    intercept: float
    per_100_residues: Estimate
    baseline_coef: float | None
    r2: float


def summarize(point: float, draws: FloatArray) -> Estimate:
    """Quantiles of the finite replicates; bounds are NaN when none is finite."""
    if draws.ndim != 1:
        raise ValueError("draws must be one-dimensional")
    good = draws[np.isfinite(draws)]
    bounds = np.quantile(good, [0.025, 0.975]) if good.size else np.full(2, np.nan)
    return Estimate(
        float(point), float(bounds[0]), float(bounds[1]), int(good.size), int(draws.size - good.size)
    )


def _vectors(*arrays: FloatArray) -> int:
    n = arrays[0].size
    for a in arrays:
        if a.ndim != 1 or a.size != n or n == 0:
            raise ValueError("observations must be nonempty one-dimensional arrays of equal length")
        if not np.isfinite(a).all():
            raise ValueError("observations must be finite")
    return n


def _sites(site: IntArray, n: int) -> tuple[IntArray, int]:
    if site.ndim != 1 or site.size != n or site.dtype.kind not in "iu":
        raise ValueError("site must be an integer vector aligned with the observations")
    levels, inverse = np.unique(site, return_inverse=True)
    return inverse.reshape(-1).astype(np.int64), int(levels.size)


def _multiplicities(draws: Draws, k: int) -> IntArray:
    counts = multiplicities(draws)
    if counts.shape[1] != k:
        raise ValueError("draw width must equal the number of distinct sites")
    return counts


def _site_sum(weights: FloatArray, idx: IntArray, k: int, u: FloatArray) -> FloatArray:
    return weights @ np.bincount(idx, weights=u, minlength=k)


def _response_frame(y: FloatArray) -> tuple[FloatArray, float, float]:
    """Fit coordinates (y - offset) / scale. One-sided responses are shifted by y[0] and scaled by the
    largest shifted magnitude. Responses whose variance may underflow or overflow are scaled by
    their peak. Others are returned unchanged.
    """
    if y.min() >= 0 or y.max() <= 0:
        shifted = y - y[0]
        peak = float(np.abs(shifted).max())
        scale = peak if peak > 0 else 1.0
        return shifted / scale, float(y[0]), scale
    peak = float(np.abs(y).max())
    if peak < np.sqrt(_TINY) or peak > np.sqrt(np.finfo(np.float64).max / y.size):
        return y / peak, 0.0, peak
    return y, 0.0, 1.0


def _standardized(design: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Columns [1, (x_j - x_j[0]) / ptp(x_j)] and spans ptp(x_j). A constant column is rank deficient."""
    span = np.ptp(design[:, 1:], axis=0)
    if (span == 0).any():
        raise ValueError("design matrix rank is deficient")
    return np.column_stack([design[:, 0], (design[:, 1:] - design[0, 1:]) / span]), span


def _point_fit(
    design: FloatArray, raw: FloatArray, fit_y: FloatArray, *, direct: bool
) -> tuple[FloatArray, FloatArray, bool]:
    """Coefficients in design units (length slope per 100), residuals, and whether standardization ran.
    The unscaled solve on design is kept only when not direct and well conditioned. Otherwise raw columns
    are shifted and span-normalized first, since dividing length by 100 before centering loses exact rank
    for adjacent integer lengths. Per-residue slopes map back after centering, then length slope is x100.
    """
    p = design.shape[1]
    if not direct:
        coef, _, rank, sv = np.linalg.lstsq(design, fit_y, rcond=None)
        if rank == p and sv[-1] > _EPS**0.25 * sv[0]:
            return np.asarray(coef, dtype=np.float64), fit_y - design @ coef, False
    scaled, span = _standardized(raw)
    inner, _, rank, _ = np.linalg.lstsq(scaled, fit_y, rcond=None)
    if rank < p:
        raise ValueError("design matrix rank is deficient")
    # A baseline equal to length/100 is a duplicate even when rounding hides it in raw coordinates.
    if p == 3 and np.linalg.matrix_rank(_standardized(design)[0]) < p:
        raise ValueError("design matrix rank is deficient")
    slopes = inner[1:] / span
    intercept = inner[0] - slopes @ raw[0, 1:]
    slopes[0] *= 100.0
    return np.insert(slopes, 0, intercept), fit_y - scaled @ inner, True


def _gram_resolved(stack: FloatArray) -> NDArray[np.bool_]:
    """Rows of stacked Gram matrices with s_min > sqrt(eps) s_max, where normal equations are kept."""
    sigma = np.linalg.svd(stack, compute_uv=False)
    return np.asarray(sigma[:, -1] > np.sqrt(_EPS) * sigma[:, 0], dtype=np.bool_)


def _draw_column(v: FloatArray, active: NDArray[np.bool_]) -> tuple[FloatArray, FloatArray]:
    """Rows (v - origin) / scale over the active entries, zero elsewhere, and the (b,) scales.
    The origin is 0 when the active range strictly straddles 0 and its minimum otherwise.
    A constant active row is zero with scale 0. Every row needs an active entry and v must be finite.
    """
    full = np.broadcast_to(v, active.shape)
    lo = np.min(full, axis=1, where=active, initial=np.inf)
    hi = np.max(full, axis=1, where=active, initial=-np.inf)
    straddle = (lo < 0) & (hi > 0)
    scale = np.maximum(-lo, hi)
    np.subtract(hi, lo, out=scale, where=~straddle)
    column = np.zeros(active.shape)
    np.subtract(full, np.where(straddle, 0.0, lo)[:, None], out=column, where=active)
    np.divide(column, np.where(scale > 0, scale, 1.0)[:, None], out=column, where=active)
    return column, scale


def _direct_slopes(
    raw: FloatArray, score_delta: FloatArray, weights: FloatArray, idx: IntArray
) -> FloatArray:
    """Length slopes per 100 in response units, one per row of weights, from sqrt-weighted columns
    shifted and scaled within each draw. A draw is NaN unless length varies and the design reaches full
    rank, also with length replaced by length/100. A nuisance column constant on the draw adds no rank.
    """
    n, p = raw.shape
    roots = np.sqrt(weights[:, idx])
    active = roots > 0
    length, length_scale = _draw_column(raw[:, 1], active)
    response, response_scale = _draw_column(score_delta, active)
    weighted = np.empty((*roots.shape, p))
    weighted[:, :, 0] = roots
    np.multiply(roots, length, out=weighted[:, :, 1])
    required = np.full(roots.shape[0], 2)
    if p == 3:
        nuisance, nuisance_scale = _draw_column(raw[:, 2], active)
        np.multiply(roots, nuisance, out=weighted[:, :, 2])
        required += nuisance_scale > 0
    coef = np.linalg.pinv(weighted, rcond=max(n, p) * _EPS) @ (roots * response)[:, :, None]
    identified = (length_scale > 0) & (np.linalg.matrix_rank(weighted) >= required)
    if p == 3:
        per_100, _ = _draw_column(raw[:, 1] / 100.0, active)
        np.multiply(roots, per_100, out=weighted[:, :, 1])
        identified &= np.linalg.matrix_rank(weighted) >= required
    slope = np.full(roots.shape[0], np.nan)
    np.divide(coef[:, 1, 0], length_scale, out=slope, where=identified)
    return np.asarray(slope * 100.0 * response_scale, dtype=np.float64)


def suffix_fit(
    suffix_length: FloatArray,
    score_delta: FloatArray,
    site: IntArray,
    draws: Draws,
    baseline: FloatArray | None = None,
    *,
    solver: Literal["direct", "moments"] = "direct",
) -> Slope:
    """OLS on [1, suffix_length/100, baseline] with site bootstrap on (y - offset) / scale.
    "direct" refits each draw on the sqrt-weighted standardized design, never forming a Gram matrix.
    "moments" keeps archived per-site Gram sums and refits unresolved draws directly.
    A rank-deficient full design raises. A drawn slope needs a rank increase over nuisance columns.
    """
    if solver not in ("direct", "moments"):
        raise ValueError(f"unknown solver {solver!r}")
    covariates = [] if baseline is None else [baseline]
    n = _vectors(suffix_length, score_delta, *covariates)
    idx, k = _sites(site, n)
    cols = [np.ones(n), suffix_length / 100] + covariates
    design = np.column_stack(cols)
    raw = np.column_stack([np.ones(n), suffix_length, *covariates])
    fit_y, offset, scale = _response_frame(score_delta)
    coef, residual, use_design = _point_fit(design, raw, fit_y, direct=solver == "direct")
    weights = _multiplicities(draws, k).astype(np.float64)
    if use_design:
        boot, bad = np.empty(weights.shape[0]), np.ones(weights.shape[0], dtype=np.bool_)
    else:
        p = len(cols)
        gram = np.stack([_site_sum(weights, idx, k, u * v) for u in cols for v in cols], 1)
        rhs = np.stack([_site_sum(weights, idx, k, u * fit_y) for u in cols], 1)
        stack = gram.reshape(-1, p, p)
        boot = (np.linalg.pinv(stack, rcond=_PINV_RCOND) @ rhs[:, :, None])[:, 1, 0] * scale
        bad = ~_gram_resolved(stack)
    # Normal equations square the condition number, so unresolved rows are refit on the weighted design
    # with columns shifted and scaled within each draw. Absent observations never enter that scaling.
    if bad.any():
        boot[bad] = _direct_slopes(raw, score_delta, weights[bad], idx)
    spread = 0.0 if np.all(fit_y == fit_y[0]) else np.var(fit_y)
    r2 = float("nan") if spread == 0.0 else float(1 - np.var(residual) / spread)
    return Slope(
        float(coef[0] * scale + offset),
        summarize(float(coef[1] * scale), boot),
        float(coef[2] * scale) if baseline is not None else None,
        r2,
    )


def _cubic_oof(suffix_length: FloatArray, score_delta: FloatArray, site: IntArray) -> FloatArray:
    design = np.vander(suffix_length / 100, 4)
    out = np.empty_like(score_delta)
    for fold in range(_FOLDS):
        hold = site % _FOLDS == fold
        if hold.any():
            if hold.all():
                raise ValueError("out-of-fold fit needs observations outside each fold")
            out[hold] = design[hold] @ np.linalg.lstsq(design[~hold], score_delta[~hold], rcond=None)[0]
    return out


def corrections(
    suffix_length: FloatArray,
    site: IntArray,
    reference_score: FloatArray,
    comparison_score: FloatArray,
    suffix_score_delta: FloatArray,
    slope_per_100_residues: float,
) -> dict[str, FloatArray]:
    """Scores net of suffix effects: linear, 5-fold cubic, site means, leave-one-out site means."""
    n = _vectors(suffix_length, reference_score, comparison_score, suffix_score_delta)
    if not np.isfinite(slope_per_100_residues):
        raise ValueError("slope_per_100_residues must be finite")
    idx, _ = _sites(site, n)
    if np.bincount(idx).min() < 2:
        raise ValueError("leave-one-out centering needs at least two observations per site")
    total_delta = comparison_score - reference_score
    return {
        "raw": comparison_score.copy(),
        "linear": comparison_score - slope_per_100_residues * suffix_length / 100,
        "cubic_oof": comparison_score - _cubic_oof(suffix_length, total_delta, site),
        "site_R4": _group_center(suffix_score_delta, idx, subtract_from=comparison_score)[1],
        "site_total": _group_center(
            comparison_score, idx, reference=reference_score, subtract_from=comparison_score
        )[1],
        "loo_R4": _group_center(
            suffix_score_delta, idx, leave_one_out=True, subtract_from=comparison_score
        )[1],
        "loo_total": _group_center(
            comparison_score,
            idx,
            leave_one_out=True,
            reference=reference_score,
            subtract_from=comparison_score,
        )[1],
    }


def _replicate_counts(draws: Draws, idx: IntArray, k: int) -> IntArray:
    boot = _multiplicities(draws, k)[:, idx]
    return np.vstack([np.ones((1, idx.size), dtype=np.int64), boot])


def rho_difference(
    y: FloatArray, base: FloatArray, other: FloatArray, site: IntArray, draws: Draws
) -> Estimate:
    """Weighted Spearman rho(y, other) - rho(y, base); point from the unit-weight row."""
    return rho_differences(y, base, (other,), site, draws)[0]


def rho_differences(
    y: FloatArray, base: FloatArray, others: Sequence[FloatArray], site: IntArray, draws: Draws
) -> tuple[Estimate, ...]:
    """Weighted Spearman rho(y, other) - rho(y, base) per other on shared rows; point from row 0."""
    if not others:
        raise ValueError("others must be nonempty")
    n = _vectors(y, base, *others)
    idx, k = _sites(site, n)
    rho = weighted_correlations(y, (base, *others), _replicate_counts(draws, idx, k))
    diffs = tuple(r - rho[0] for r in rho[1:])
    return tuple(summarize(float(d[0]), d[1:]) for d in diffs)


def pool_slots(values: NDArray[_Float], slots: IntArray) -> NDArray[_Float]:
    """Rows of values[i, d, :, q] over d, layer, then query q in [slots[i, d], 190]."""
    if values.ndim != 4 or values.shape[0] == 0 or values.shape[1] != 2 or values.shape[3] != 192:
        raise ValueError("values must have shape (n, 2, layers, 192) with n > 0")
    if slots.shape != (values.shape[0], 2) or slots.dtype.kind not in "iu":
        raise ValueError("slots must be an integer array of shape (n, 2)")
    if (slots < 1).any() or (slots > 190).any() or (slots.sum(axis=1) != 191).any():
        raise ValueError("slot starts must lie in [1, 190] and sum to 191 per row")
    query = np.arange(192)
    keep = (query >= slots[:, :, None, None]) & (query <= 190)
    return values[np.broadcast_to(keep, values.shape)].reshape(values.shape[0], -1)


def margin_features(
    logit: NDArray[np.float32], second: NDArray[np.float32], calibration: NDArray[np.bool_]
) -> tuple[float, dict[str, FloatArray]]:
    """tau = q01 of calibration margins and seven margin predictors; quantiles taken in float32."""
    if logit.dtype != np.float32 or second.dtype != np.float32:
        raise ValueError("logit and second must be float32")
    if logit.ndim != 2 or logit.size == 0 or second.shape != logit.shape:
        raise ValueError("logit and second must be nonempty aligned arrays of shape (n, decisions)")
    if calibration.dtype != np.bool_ or calibration.shape != (logit.shape[0],) or not calibration.any():
        raise ValueError("calibration must be a nonempty boolean vector of length n")
    if not (np.isfinite(logit).all() and np.isfinite(second).all() and (second >= 0).all()):
        raise ValueError("logit must be finite and second finite and nonnegative")
    tau = float(np.quantile(logit[calibration], 0.01))
    p01 = np.quantile(logit, 0.01, axis=1)
    p05 = np.quantile(logit, 0.05, axis=1)
    count = (logit <= tau).sum(axis=1)
    return tau, {
        "neg_min": -logit.min(axis=1).astype(np.float64),
        "max_w2": second.max(axis=1).astype(np.float64),
        "count_le": count.astype(np.float64),
        "frac_le": count / logit.shape[1],
        "zero_count": (logit == 0).sum(axis=1).astype(np.float64),
        "neg_p01": -p01.astype(np.float64),
        "neg_p05": -p05.astype(np.float64),
    }


def _class_histogram(counts: FloatArray, level: IntArray, mask: IntArray, m: int) -> FloatArray:
    rows = counts.shape[0]
    flat = (np.arange(rows, dtype=np.int64)[:, None] * m + level[mask]).ravel()
    hist = np.bincount(flat, weights=counts[:, mask].ravel(), minlength=rows * m)
    return hist.astype(np.float64, copy=False).reshape(rows, m)


def binary_auc(
    score: FloatArray, positive: NDArray[np.bool_], site: IntArray, draws: Draws
) -> Estimate:
    """AUROC with half credit for ties from weighted level histograms; NaN if a class is empty."""
    n = _vectors(score)
    if positive.dtype != np.bool_ or positive.shape != score.shape:
        raise ValueError("positive must be a boolean vector aligned with score")
    idx, k = _sites(site, n)
    counts = _replicate_counts(draws, idx, k).astype(np.float64)
    level = np.unique(score, return_inverse=True)[1].reshape(-1).astype(np.int64)
    m = int(level.max()) + 1
    pos = _class_histogram(counts, level, np.flatnonzero(positive), m)
    neg = _class_histogram(counts, level, np.flatnonzero(~positive), m)
    below = np.add.accumulate(neg, axis=1)
    pairs = np.add.accumulate(pos * (below - 0.5 * neg), axis=1)[:, -1]
    n_pos = np.add.accumulate(pos, axis=1)[:, -1]
    n_neg = below[:, -1]
    ok = (n_pos > 0) & (n_neg > 0)
    auc = np.full(counts.shape[0], np.nan)
    auc[ok] = pairs[ok] / (n_pos[ok] * n_neg[ok])
    return summarize(float(auc[0]), auc[1:])
