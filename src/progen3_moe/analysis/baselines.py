"""Zero-shot baselines: equal-site W and Spearman, global Spearman, and stratified pooled scores."""

import itertools
import math
import random
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from ..resampling import draw_sites, interval, multiplicities, weighted_spearman
from ..types import FloatArray, IntArray, Interval


@dataclass(frozen=True, slots=True)
class Baseline:
    """Equal-site means over sites with at least min_size variants, plus all-row Spearman."""

    n_variants: int
    n_sites: int
    k_eligible: int
    k_w_defined: int
    k_rho_defined: int
    comparable_pairs: int
    w: Interval
    rho: Interval
    global_rho: Interval

    def __post_init__(self) -> None:
        counts = (self.n_variants, self.n_sites, self.k_eligible, self.k_w_defined, self.k_rho_defined)
        if min(counts) < 0 or self.comparable_pairs < 0:
            raise ValueError("counts must be nonnegative")
        if max(self.k_w_defined, self.k_rho_defined) > self.k_eligible or self.k_eligible > self.n_sites:
            raise ValueError("defined <= eligible <= sites must hold")


@dataclass(frozen=True, slots=True)
class PanelScore:
    """W and Spearman of a pooled panel with unique-row stratified bootstrap intervals."""

    comparable_pairs: int
    w: Interval
    rho: Interval

    def __post_init__(self) -> None:
        if self.comparable_pairs < 0:
            raise ValueError("comparable_pairs must be nonnegative")


def _check(name: str, x: object, dtype: type[np.generic]) -> None:
    if not isinstance(x, np.ndarray) or x.ndim != 1 or x.dtype != dtype:
        raise ValueError(f"{name} must be a one-dimensional {np.dtype(dtype).name} array")
    if x.size == 0:
        raise ValueError(f"{name} must be nonempty")
    if dtype is np.float64 and not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")


def _sum(rows: FloatArray) -> FloatArray:
    """Row sums with a two-sum error term added back; locally compensated to match the compensated reference sums."""
    end = np.add.accumulate(rows, axis=1)
    prev = np.concatenate([np.zeros((rows.shape[0], 1)), end[:, :-1]], axis=1)
    loss = np.where(np.abs(prev) >= np.abs(rows), (prev - end) + rows, (rows - end) + prev)
    return end[:, -1] + np.add.accumulate(loss, axis=1)[:, -1]


def _mean(rows: FloatArray) -> FloatArray:
    """Row means over non-NaN entries; NaN where a row has none."""
    live = ~np.isnan(rows)
    count = live.sum(axis=1)
    out = np.full(rows.shape[0], np.nan)
    np.divide(_sum(np.where(live, rows, 0.0)), count, out=out, where=count > 0)
    return out


def _interval(point: float, reps: FloatArray, units: int) -> Interval:
    """Interval with SD recomputed from the compensated mean and squared deviations of sorted finite replicates."""
    base = interval(point, reps, units)
    valid = np.sort(reps[~np.isnan(reps)])
    n = int(valid.size)
    if n < 2:
        return base
    mean = float(_sum(valid[None, :])[0]) / n
    total = float(_sum(np.float_power(valid - mean, 2.0)[None, :])[0])
    return replace(base, se=math.sqrt(total / (n - 1)))


def _pair_weights(y: FloatArray, s: FloatArray) -> tuple[IntArray, IntArray]:
    """Matrices 2*credit and indicator over assay-distinct pairs; score ties earn credit 1/2."""
    gap = y[:, None] - y[None, :]
    sgap = s[:, None] - s[None, :]
    distinct = gap != 0.0
    agree = (np.sign(sgap) * np.sign(gap) > 0.0) * 2 + (sgap == 0.0)
    return (agree * distinct).astype(np.int64), distinct.astype(np.int64)


def _w_draws(m: IntArray, y: FloatArray, s: FloatArray) -> tuple[FloatArray, IntArray]:
    """W = (sum_{i<j} m_i m_j credit) / (sum_{i<j} m_i m_j) per multiplicity row, with integer sums."""
    credit, distinct = _pair_weights(y, s)
    num = ((m @ credit) * m).sum(axis=1)
    den = ((m @ distinct) * m).sum(axis=1)
    out = np.full(m.shape[0], np.nan)
    np.divide(num.astype(np.float64), 2.0 * den, out=out, where=den > 0)
    return out, den // 2


def _centered_midranks(v: FloatArray, live: NDArray[np.bool_], n: IntArray) -> FloatArray:
    """Midranks of live entries of each row minus (n + 1) / 2; zero on padding."""
    other = live[:, None, :]
    below = (other & (v[:, None, :] < v[:, :, None])).sum(axis=2)
    tied = (other & (v[:, None, :] == v[:, :, None])).sum(axis=2)
    rank = below + 0.5 * (tied + 1.0)
    return np.where(live, rank - 0.5 * (n[:, None] + 1.0), 0.0)


def evaluate(
    site: IntArray,
    outcome: FloatArray,
    score: FloatArray,
    *,
    min_size: int = 10,
    n_boot: int = 1000,
    seed: int = 20260414,
) -> Baseline:
    """Equal-site W and Spearman over sites with >= min_size rows; whole-site bootstrap draws."""
    _check("site", site, np.int64)
    _check("outcome", outcome, np.float64)
    _check("score", score, np.float64)
    if not site.shape == outcome.shape == score.shape:
        raise ValueError("site, outcome and score must have equal length")
    if min_size < 1:
        raise ValueError("min_size must be positive")
    n = site.size
    sites, inverse, count = np.unique(site, return_inverse=True, return_counts=True)
    start = np.cumsum(count) - count
    order = np.argsort(site, kind="stable")
    eligible = count >= min_size
    k = int(eligible.sum())
    if k == 0:
        raise ValueError("no site has min_size variants")
    size = count[eligible]
    lane = np.arange(int(size.max()))
    live = lane[None, :] < size[:, None]
    gather = order[np.minimum(start[eligible][:, None] + lane[None, :], n - 1)]
    y, x = outcome[gather], score[gather]
    pair = live[:, :, None] & live[:, None, :] & np.triu(np.ones((lane.size,) * 2, dtype=np.bool_), k=1)
    pair &= (y[:, :, None] - y[:, None, :]) != 0.0
    sgap = x[:, :, None] - x[:, None, :]
    agree = (np.sign(sgap) * np.sign(y[:, :, None] - y[:, None, :]) > 0.0) * 2 + (sgap == 0.0)
    total = pair.sum(axis=(1, 2))
    w = np.full(k, np.nan)
    np.divide((agree * pair).sum(axis=(1, 2)).astype(np.float64), 2.0 * total, out=w, where=total > 0)
    da, db = _centered_midranks(x, live, size), _centered_midranks(y, live, size)
    sab, saa, sbb = (np.add.accumulate(v, axis=1)[:, -1] for v in (da * db, da * da, db * db))
    ok = (saa > 0.0) & (sbb > 0.0)
    rho = np.full(k, np.nan)
    rho[ok] = sab[ok] / np.sqrt(saa[ok] * sbb[ok])

    draws = draw_sites(k, n_boot, seed)
    w_iv = _interval(float(_mean(w[None, :])[0]), _mean(w[draws]), k)
    rho_iv = _interval(float(_mean(rho[None, :])[0]), _mean(rho[draws]), k)
    counts = multiplicities(draw_sites(sites.size, n_boot, seed))[:, inverse]
    one = np.ones((1, n), dtype=np.int64)
    global_iv = _interval(
        float(weighted_spearman(score, outcome, one)[0]),
        weighted_spearman(score, outcome, counts),
        int(sites.size),
    )
    return Baseline(
        n_variants=n,
        n_sites=int(sites.size),
        k_eligible=k,
        k_w_defined=int(np.isfinite(w).sum()),
        k_rho_defined=int(np.isfinite(rho).sum()),
        comparable_pairs=int(total.sum()),
        w=w_iv,
        rho=rho_iv,
        global_rho=global_iv,
    )


def pooled(
    strata: IntArray,
    outcome: FloatArray,
    raw_ll: FloatArray,
    *,
    n_boot: int = 1000,
    seed: int = 20260414,
) -> PanelScore:
    """W and Spearman of unique rows; bootstrap redraws rows within each stratum, sizes fixed."""
    _check("strata", strata, np.int64)
    _check("outcome", outcome, np.float64)
    _check("raw_ll", raw_ll, np.float64)
    if not strata.shape == outcome.shape == raw_ll.shape:
        raise ValueError("strata, outcome and raw_ll must have equal length")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    n = strata.size
    order = np.argsort(strata, kind="stable")
    y, x = outcome[order], raw_ll[order]
    _, start, count = np.unique(strata[order], return_index=True, return_counts=True)
    widths = np.repeat(count, count).tolist()
    rng = random.Random(seed)
    pick = np.fromiter(
        map(rng.randrange, itertools.chain.from_iterable(itertools.repeat(widths, n_boot))),
        dtype=np.int64,
        count=n_boot * n,
    ).reshape(n_boot, n)
    rows = pick + np.repeat(start, count)[None, :] + np.arange(n_boot)[:, None] * n
    m = np.bincount(rows.ravel(), minlength=n_boot * n).reshape(n_boot, n).astype(np.int64)
    one = np.ones((1, n), dtype=np.int64)
    w_point, pairs = _w_draws(one, y, x)
    w_draw, _ = _w_draws(m, y, x)
    return PanelScore(
        comparable_pairs=int(pairs[0]),
        w=_interval(float(w_point[0]), w_draw, n),
        rho=_interval(float(weighted_spearman(x, y, one)[0]), weighted_spearman(x, y, m), n),
    )
