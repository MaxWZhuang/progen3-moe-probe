"""Rank-shift and AUROC sensitivity checks over position-grouped and token-level observations."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..metrics import rank_auc
from ..resampling import _group_center, rounded_sum, weighted_correlations
from ..types import FloatArray, IntArray
from .paired import within_sites


@dataclass(frozen=True, slots=True)
class RankShift:
    """Spearman(scores, y) - Spearman(reference, y) over retained rows, position means and centred rows."""

    n: int
    sites: int
    global_rho: float
    means_rho: float
    pooled_centered_rho: float


@dataclass(frozen=True, slots=True)
class StratifiedAUC:
    """AUROC overall, on positions holding both classes, pooled over within-position pairs and site-averaged."""

    sites: int
    n_matched: int
    pairs: int
    overall: float
    matched: float
    pair_pooled: float
    site_equal: float


@dataclass(frozen=True, slots=True)
class TokenAUC:
    """Midrank AUROC with the predictor level, zero and cross-class tie counts behind it."""

    n: int
    positive: int
    levels: int
    zeros: int
    ties: int
    pairs: int
    auroc: float


def _check_positions(positions: IntArray) -> int:
    if positions.ndim != 1 or positions.dtype != np.int64 or positions.size == 0:
        raise ValueError("positions must be a nonempty one-dimensional int64 array")
    return int(positions.size)


def _check_floats(n: int, *arrays: FloatArray) -> None:
    if any(a.dtype != np.float64 or a.shape != (n,) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("numeric inputs must be finite float64 vectors aligned with positions")


def _check_labels(n: int, positive: NDArray[np.bool_]) -> None:
    if positive.dtype != np.bool_ or positive.shape != (n,):
        raise ValueError("positive must be a bool vector aligned with positions")


def _contrast(y: FloatArray, reference: FloatArray, scores: FloatArray) -> float:
    """Spearman(scores, y) - Spearman(reference, y) with unit multiplicities, NaN where undefined."""
    counts = np.ones((1, y.size), dtype=np.int64)
    rho_scores, rho_reference = weighted_correlations(y, (scores, reference), counts)
    return float(rho_scores[0] - rho_reference[0])


def rank_shift(
    positions: IntArray, y: FloatArray, reference: FloatArray, scores: FloatArray, *, min_size: int = 1
) -> RankShift:
    """Midrank Spearman contrast on retained rows, per-position means and centred residuals.

    Means and residuals are exact rationals rounded once, so equal-valued positions keep their exact
    value as mean and exactly zero residuals, preserving ties.
    """
    n = _check_positions(positions)
    _check_floats(n, y, reference, scores)
    if min_size < 1:
        raise ValueError("min_size must be positive")
    _, inverse, counts = np.unique(positions, return_inverse=True, return_counts=True)
    rows = (counts >= min_size)[inverse]
    if not rows.any():
        raise ValueError("no position has at least min_size rows")
    _, first, inv, size = np.unique(
        positions[rows], return_index=True, return_inverse=True, return_counts=True
    )
    yv, rv, sv = y[rows], reference[rows], scores[rows]
    ym, yr = _group_center(yv, inv)
    rm, rr = _group_center(rv, inv)
    sm, sr = _group_center(sv, inv)
    return RankShift(
        n=int(yv.size),
        sites=int(size.size),
        global_rho=_contrast(yv, rv, sv),
        means_rho=_contrast(ym[first], rm[first], sm[first]),
        pooled_centered_rho=_contrast(yr, rr, sr),
    )


def stratified_auc(positions: IntArray, positive: NDArray[np.bool_], scores: FloatArray) -> StratifiedAUC:
    """AUROC on positions with both classes, pooled as sum of doubled credits over 2 * pairs, and per site."""
    n = _check_positions(positions)
    _check_labels(n, positive)
    _check_floats(n, scores)
    stats = within_sites(positions, positive.astype(np.float64), scores[:, None], min_size=2)
    eligible = stats.pairs > 0
    if not eligible.any():
        raise ValueError("no position contains both classes")
    pairs = int(stats.pairs[eligible].sum())
    w = stats.concordance[eligible, 0]
    credits = np.rint(2.0 * stats.pairs[eligible] * w).astype(np.int64)
    rows = np.isin(positions, stats.positions[eligible])
    return StratifiedAUC(
        sites=int(w.size),
        n_matched=int(rows.sum()),
        pairs=pairs,
        overall=rank_auc(scores, positive),
        matched=rank_auc(scores[rows], positive[rows]),
        pair_pooled=int(credits.sum()) / (2 * pairs),
        site_equal=float(rounded_sum(w[None, :])[0]) / w.size,
    )


def token_auc(positive: NDArray[np.bool_], scores: FloatArray) -> TokenAUC:
    """Midrank AUROC with level count, exact zeros and sum_v n1(v) n0(v) cross-class ties."""
    if positive.ndim != 1 or positive.size == 0:
        raise ValueError("positive must be a nonempty one-dimensional vector")
    n = int(positive.size)
    _check_labels(n, positive)
    _check_floats(n, scores)
    n1 = int(positive.sum())
    if n1 == 0 or n1 == n:
        raise ValueError("positive must contain both classes")
    levels, inverse = np.unique(scores, return_inverse=True)
    up = np.bincount(inverse[positive], minlength=levels.size)
    down = np.bincount(inverse[~positive], minlength=levels.size)
    return TokenAUC(
        n=n,
        positive=n1,
        levels=int(levels.size),
        zeros=int(np.count_nonzero(scores == 0.0)),
        ties=int(np.dot(up, down)),
        pairs=n1 * (n - n1),
        auroc=rank_auc(scores, positive),
    )
