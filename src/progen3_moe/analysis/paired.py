"""Within-site concordance and rank correlation of several score arms against one outcome."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..resampling import interval, ordered_mean
from ..types import Draws, FloatArray, IntArray, Interval


@dataclass(frozen=True, slots=True, eq=False)
class SiteStatistics:
    """Eligible sites in ascending position with sizes, unequal-outcome pairs, and (sites, arms) W and rho."""

    positions: IntArray
    sizes: IntArray
    pairs: IntArray
    concordance: FloatArray
    spearman: FloatArray

    def __post_init__(self) -> None:
        shape = self.positions.shape
        if self.positions.ndim != 1 or self.sizes.shape != shape or self.pairs.shape != shape:
            raise ValueError("per-site vectors must be one-dimensional and aligned")
        if self.concordance.ndim != 2 or self.concordance.shape != self.spearman.shape:
            raise ValueError("concordance and spearman must share a (sites, arms) shape")
        if self.concordance.shape[0] != shape[0]:
            raise ValueError("per-arm matrices must have one row per site")


def _signs(values: FloatArray, valid: NDArray[np.bool_]) -> NDArray[np.int8]:
    """sign(v_i - v_j) over (site, i, j, column) by comparison, zero wherever i or j is padding."""
    a, b = values[:, :, None, :], values[:, None, :, :]
    out = (a > b).astype(np.int8) - (a < b).astype(np.int8)
    out *= (valid[:, :, None] & valid[:, None, :])[..., None]
    return out


def _ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    """numerator / denominator where denominator > 0, NaN elsewhere."""
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def within_sites(
    positions: IntArray, outcomes: FloatArray, scores: FloatArray, *, min_size: int = 10
) -> SiteStatistics:
    """W = (P + sum_{i<j} x_ij y_ij) / (2P) over P unequal-outcome pairs, and rho from 2*centered midranks."""
    n = positions.size
    if positions.ndim != 1 or positions.dtype != np.int64 or n == 0:
        raise ValueError("positions must be a nonempty one-dimensional int64 array")
    if outcomes.dtype != np.float64 or outcomes.shape != (n,) or not np.isfinite(outcomes).all():
        raise ValueError("outcomes must be finite float64 and aligned with positions")
    if scores.dtype != np.float64 or scores.ndim != 2 or scores.shape[0] != n or scores.shape[1] < 1:
        raise ValueError("scores must be float64 with shape (n, arms) and at least one arm")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if min_size < 2:
        raise ValueError("min_size must be at least 2")

    order = np.argsort(positions, kind="stable")
    ordered = positions[order]
    starts = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    counts = np.diff(np.append(starts, n))
    keep = counts >= min_size
    if not keep.any():
        raise ValueError("no site has at least min_size observations")

    group = np.repeat(np.arange(counts.size), counts)
    member = keep[group]
    rows = (np.cumsum(keep) - 1)[group][member]
    cols = (np.arange(n) - starts[group])[member]
    chosen = order[member]
    sizes = counts[keep].astype(np.int64)
    valid = np.arange(int(sizes.max())) < sizes[:, None]

    y = np.zeros((*valid.shape, 1))
    y[rows, cols, 0] = outcomes[chosen]
    x = np.zeros((*valid.shape, scores.shape[1]))
    x[rows, cols] = scores[chosen]
    sy, sx = _signs(y, valid), _signs(x, valid)

    pairs = (np.count_nonzero(sy, axis=(1, 2, 3)) // 2).astype(np.int64)
    upper = (sx * sy).sum(axis=(1, 2), dtype=np.int64) // 2
    concordance = _ratio((pairs[:, None] + upper).astype(np.float64), 2.0 * pairs[:, None])

    rx, ry = sx.sum(axis=2, dtype=np.int64), sy.sum(axis=2, dtype=np.int64)
    sxy = (rx * ry).sum(axis=1).astype(np.float64)
    ssx = (rx * rx).sum(axis=1).astype(np.float64)
    ssy = (ry * ry).sum(axis=1).astype(np.float64)
    spearman = _ratio(sxy, np.sqrt(ssx * ssy))
    return SiteStatistics(ordered[starts][keep], sizes, pairs, concordance, spearman)


def site_interval(difference: FloatArray, draws: Draws) -> Interval:
    """Ordered mean of per-site differences with its resampled SE and percentile interval."""
    if difference.ndim != 1 or difference.dtype != np.float64 or difference.size == 0:
        raise ValueError("difference must be a nonempty one-dimensional float64 array")
    if np.isinf(difference).any():
        raise ValueError("difference must not contain infinite values")
    if draws.dtype != np.uint16 or draws.ndim != 2 or draws.shape[0] < 1:
        raise ValueError("draws must be a uint16 array with shape (B, sites) and B >= 1")
    if draws.shape[1] != difference.size or int(draws.max()) >= difference.size:
        raise ValueError("draws must be aligned with difference and index its sites")
    estimate = float(ordered_mean(difference[None, :])[0])
    return interval(estimate, ordered_mean(difference[draws]), int(difference.size))
