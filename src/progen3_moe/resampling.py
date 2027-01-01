"""Whole-site resampling draws, ordered replicate means, intervals and weighted rank correlation."""

import math
import random
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .types import Draws, FloatArray, IntArray, Interval

_MAX_SITES = 65536


def draw_sites(n_sites: int, n_boot: int = 1000, seed: int = 20260414) -> Draws:
    """Row-major randrange(n_sites) stream of one Random(seed); shape (n_boot, n_sites)."""
    if not 1 <= n_sites <= _MAX_SITES:
        raise ValueError("n_sites must lie in 1..65536")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    rng = random.Random(seed)
    flat = np.fromiter(
        (rng.randrange(n_sites) for _ in range(n_boot * n_sites)),
        dtype=np.uint16,
        count=n_boot * n_sites,
    )
    return flat.reshape(n_boot, n_sites)


def multiplicities(draws: Draws) -> IntArray:
    """Row-wise bincount of site indices over width = draws.shape[1]; shape (n_boot, width)."""
    if draws.ndim != 2 or draws.dtype != np.uint16:
        raise ValueError("draws must be a two-dimensional uint16 array")
    if draws.size == 0:
        raise ValueError("draws must be nonempty")
    rows, width = draws.shape
    if width > _MAX_SITES:
        raise ValueError("draw width must not exceed 65536")
    if int(draws.max()) >= width:
        raise ValueError("site indices must lie in [0, width)")
    offset = np.arange(rows, dtype=np.int64)[:, None] * width
    flat = (draws.astype(np.int64) + offset).ravel()
    return np.bincount(flat, minlength=rows * width).reshape(rows, width).astype(np.int64)


def ordered_mean(x: FloatArray) -> FloatArray:
    """Row means, left-to-right sum of finite entries over their count; NaN without support."""
    if x.ndim != 2 or x.dtype != np.float64:
        raise ValueError("x must be a two-dimensional float64 array")
    finite = np.isfinite(x)
    # Left-to-right order is required for bitwise historical replay, as sum may reassociate cancellation.
    total = np.add.accumulate(np.where(finite, x, 0.0), axis=1)[:, -1] if x.shape[1] else np.zeros(x.shape[0])
    count = finite.sum(axis=1)
    out = np.full(total.shape, np.nan)
    np.divide(total, count, out=out, where=count > 0)
    return out


def rounded_sum(x: FloatArray) -> FloatArray:
    """Sum finite float64 rows exactly in units of 2**-1127 and round once to float64."""
    if x.ndim != 2 or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("x must be a finite two-dimensional float64 array")
    total = _units(x).sum(axis=1)
    return np.asarray(total / np.array(1 << 1127, dtype=object), dtype=np.float64)


def _units(x: FloatArray) -> NDArray[np.object_]:
    """Exact integer multiples of 2**-1127 equal to the finite float64 entries of x."""
    mantissa, exponent = np.frexp(x)
    scaled = np.asarray((mantissa * 2.0**53).astype(np.int64), dtype=object)
    shift = np.asarray(exponent.astype(np.int64) + 1074, dtype=object)
    return np.asarray(scaled << shift, dtype=object)


def _group_center(
    values: FloatArray,
    idx: IntArray,
    *,
    leave_one_out: bool = False,
    reference: FloatArray | None = None,
    subtract_from: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Exact group means and residuals, each rounded only once to retain ties under permutation.

    With reference, the centered quantity is values - reference in exact units. With subtract_from,
    the residual is subtract_from minus the group mean instead of the centered quantity's residual.
    """
    if values.ndim != 1 or idx.shape != values.shape:
        raise ValueError("values and idx must be one-dimensional and aligned")
    if reference is not None and reference.shape != values.shape:
        raise ValueError("reference must match values")
    if subtract_from is not None and subtract_from.shape != values.shape:
        raise ValueError("subtract_from must match values")
    u = _units(values) if reference is None else _units(values) - _units(reference)
    target = u if subtract_from is None else _units(subtract_from)
    counts = np.bincount(idx)
    sums = np.zeros(counts.size, dtype=object)
    np.add.at(sums, idx, u)
    num = sums[idx]
    den = counts[idx].astype(object)
    if leave_one_out:
        if (counts[idx] <= 1).any():
            raise ValueError("leave_one_out requires at least two entries per group")
        num = num - u
        den = den - 1
    divisor = den * (1 << 1127)
    return np.asarray(num / divisor, np.float64), np.asarray((target * den - num) / divisor, np.float64)


def _quantile(valid: FloatArray, q: float) -> float:
    """Type-7 quantile v[lo] + (v[hi] - v[lo]) (pos - lo), pos = (n - 1) q, of sorted values."""
    pos = (valid.size - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(valid[lo] + (valid[hi] - valid[lo]) * (pos - lo))


def interval(estimate: float, draws: FloatArray, n_units: int) -> Interval:
    """Ordered SD (ddof=1) and type-7 2.5%/97.5% quantiles of the non-NaN replicates; NaN if undefined."""
    if draws.ndim != 1 or draws.dtype != np.float64:
        raise ValueError("draws must be a one-dimensional float64 array")
    if np.isinf(draws).any():
        raise ValueError("draws must not contain infinite values")
    valid = np.sort(draws[~np.isnan(draws)])
    n = int(valid.size)
    se = math.nan
    low = high = math.nan
    if n >= 2:
        mean = np.add.accumulate(valid)[-1] / n
        # float_power evaluates d**2 through pow, matching Python's float ** 2 rounding; np.square can differ in the last bit.
        squares = np.float_power(valid - mean, 2.0)
        se = math.sqrt(float(np.add.accumulate(squares)[-1]) / (n - 1))
    if n >= 1:
        low, high = _quantile(valid, 0.025), _quantile(valid, 0.975)
    return Interval(
        estimate=estimate,
        se=se,
        ci_low=low,
        ci_high=high,
        n_boot=int(draws.size),
        n_valid_draws=n,
        n_degenerate_draws=int(draws.size) - n,
        n_units=n_units,
    )


def _row_totals(counts: IntArray) -> IntArray:
    """Row sums of nonnegative counts; ValueError if an exact row total exceeds the int64 maximum."""
    top = int(np.iinfo(np.int64).max)
    limit = top // counts.shape[1]
    if counts.max(initial=0) > limit:
        heavy = counts[counts.max(axis=1) > limit]
        if int(heavy.sum(axis=1, dtype=object).max()) > top:
            raise ValueError("row totals of counts overflow int64")
    return np.asarray(counts.sum(axis=1), dtype=np.int64)


def _centred_ranks(v: FloatArray, counts: IntArray, centre: FloatArray) -> FloatArray:
    """Weighted midranks (mass below + (mass tied + 1) / 2) less centre, from sorted tie-group mass sums."""
    order = np.argsort(v, kind="stable")
    sv = v[order]
    first = np.concatenate(([True], sv[1:] != sv[:-1]))
    group = np.empty(v.size, dtype=np.int64)
    group[order] = np.cumsum(first) - 1
    tied = counts[:, order]
    if not first.all():
        tied = np.add.reduceat(tied, np.flatnonzero(first), axis=1)
    rank = tied.astype(np.float64)
    rank += 1.0
    rank *= 0.5
    np.add.accumulate(tied, axis=1, out=tied)
    rank[:, 1:] += tied[:, :-1]
    rank -= centre
    return np.asarray(rank[:, group], dtype=np.float64)


def _ordered_row_sum(a: FloatArray) -> FloatArray:
    """Left-to-right row sums by in-place running totals of the scratch array a."""
    np.add.accumulate(a, axis=1, out=a)
    return a[:, -1].copy()


def weighted_correlations(
    x: FloatArray, columns: Sequence[FloatArray], counts: IntArray
) -> tuple[FloatArray, ...]:
    """Weighted Pearson correlation of midranks about (n + 1) / 2 of x with each column, per count row.

    Entries are NaN if n < 2 or a rank variance vanishes. Ranks, centres and the variance of x are shared.
    """
    if not columns:
        raise ValueError("columns must be nonempty")
    if any(v.ndim != 1 or v.shape != x.shape or v.size == 0 for v in (x, *columns)):
        raise ValueError("x and y must be nonempty one-dimensional arrays of equal length")
    if counts.ndim != 2 or counts.shape[1] != x.size or counts.dtype != np.int64:
        raise ValueError("counts must be an int64 array of shape (n_draws, n)")
    if not all(np.isfinite(v).all() for v in (x, *columns)):
        raise ValueError("x and y must be finite")
    if counts.min(initial=0) < 0:
        raise ValueError("counts must be nonnegative")
    n = _row_totals(counts).astype(np.float64)
    centre = (0.5 * (n + 1.0))[:, None]
    da = _centred_ranks(x, counts, centre)
    ma = counts * da
    prod = np.multiply(ma, da, out=da)
    saa = _ordered_row_sum(prod)

    def correlate(v: FloatArray) -> FloatArray:
        db = _centred_ranks(v, counts, centre)
        cdb = np.multiply(counts, db, out=prod)
        sbb = _ordered_row_sum(np.multiply(cdb, db, out=prod))
        sab = _ordered_row_sum(np.multiply(ma, db, out=prod))
        ok = (n >= 2.0) & (saa > 0.0) & (sbb > 0.0)
        out = np.full(n.shape, np.nan)
        out[ok] = sab[ok] / np.sqrt(saa[ok] * sbb[ok])
        return out

    return tuple(correlate(v) for v in columns)


def weighted_spearman(x: FloatArray, y: FloatArray, counts: IntArray) -> FloatArray:
    """Weighted Pearson correlation of midranks about (n + 1) / 2; NaN if n < 2 or a variance vanishes."""
    return weighted_correlations(x, (y,), counts)[0]
