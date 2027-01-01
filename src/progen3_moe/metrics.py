"""Pair-concordance utility, shortlist means, rank AUC and likelihood factorial decomposition."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from . import _shortlist
from .resampling import interval, multiplicities, ordered_mean
from .types import Draws, FloatArray, IntArray, Interval, PairSummary

FACTORIAL_COLUMNS: Final = ("excess_total", "excess_compute", "route_fwd", "route_pure", "interaction_nll")
_SNR_FACTOR = 2.0
_MIN_SNR_PAIRS = 10
_CLOSURE = 1e-12


@dataclass(frozen=True, slots=True, eq=False)
class Utility:
    """Site-block utility intervals with the pooled 3 x 3 transition table (rows reference, columns alternative)."""

    utility: Interval
    pooled: Interval
    equal_site_defined: Interval
    pair_weighted: Interval
    filtered_ge_min_pairs: Interval
    transitions: IntArray
    defined: int
    qualifying: int
    pairs_snr: int

    def __post_init__(self) -> None:
        if self.transitions.shape != (3, 3) or self.transitions.dtype != np.int64:
            raise ValueError("transitions must be an int64 array of shape (3, 3)")
        if not 0 <= self.qualifying <= self.defined or self.pairs_snr < self.defined:
            raise ValueError("require 0 <= qualifying <= defined <= pairs_snr")


def _credit(values: FloatArray, gap: FloatArray) -> IntArray:
    """Credit in halves, 1 + sign(score difference) sign(outcome difference), for every ordered site pair."""
    diff = values[:, :, None] - values[:, None, :]
    return np.asarray(1 + np.sign(diff) * np.sign(gap), dtype=np.int64)


def _vector(name: str, x: FloatArray, n: int) -> None:
    if x.dtype != np.float64 or x.shape != (n,):
        raise ValueError(f"{name} must be a float64 vector matching positions")


def pair_summary(
    positions: IntArray,
    outcomes: FloatArray,
    reference: FloatArray,
    alternative: FloatArray,
    sigma: FloatArray,
    min_size: int = 10,
) -> PairSummary:
    """Per-site 3 x 3 credit tables (rows reference, columns alternative) over pairs with unequal outcomes.

    Credit halves are 2 concordant, 1 score tie, 0 discordant. SNR pairs need positive finite sigmas
    and |dy| > 2 sqrt(sigma_i^2 + sigma_j^2); the shift sums alternative minus reference halves.
    """
    if positions.ndim != 1 or positions.dtype != np.int64:
        raise ValueError("positions must be a one-dimensional int64 array")
    if min_size < 1:
        raise ValueError("min_size must be positive")
    n = positions.shape[0]
    for name, x in (("outcomes", outcomes), ("reference", reference), ("alternative", alternative), ("sigma", sigma)):
        _vector(name, x, n)
    if not (np.isfinite(outcomes).all() and np.isfinite(reference).all() and np.isfinite(alternative).all()):
        raise ValueError("outcomes and scores must be finite")
    order = np.argsort(positions, kind="stable")
    sorted_positions = positions[order]
    sites, start, count = np.unique(sorted_positions, return_index=True, return_counts=True)
    keep = count >= min_size
    sites, start, count = sites[keep], start[keep], count[keep]
    s = sites.shape[0]
    if s == 0:
        empty = np.zeros(0, dtype=np.int64)
        return PairSummary(sites, np.zeros((0, 3, 3), dtype=np.int64), empty, empty)
    width = int(count.max())
    lane = np.arange(width)
    live = lane[None, :] < count[:, None]
    gather = order[np.minimum(start[:, None] + lane[None, :], n - 1)]
    y, r, a, g = outcomes[gather], reference[gather], alternative[gather], sigma[gather]
    gap = y[:, :, None] - y[:, None, :]
    upper = np.triu(np.ones((width, width), dtype=np.bool_), k=1)
    pair = live[:, :, None] & live[:, None, :] & upper & (gap != 0.0)
    credit_ref = _credit(r, gap)
    credit_alt = _credit(a, gap)
    cell = np.arange(s)[:, None, None] * 9 + credit_ref * 3 + credit_alt
    tables = np.bincount(cell[pair], minlength=s * 9).astype(np.int64).reshape(s, 3, 3)
    valid = np.isfinite(g) & (g > 0.0)
    threshold = _SNR_FACTOR * np.sqrt(g[:, :, None] ** 2 + g[:, None, :] ** 2)
    snr = pair & valid[:, :, None] & valid[:, None, :] & (np.abs(gap) > threshold)
    snr_pairs = snr.sum(axis=(1, 2), dtype=np.int64)
    shift = np.where(snr, credit_alt - credit_ref, 0).sum(axis=(1, 2), dtype=np.int64)
    return PairSummary(sites, tables, snr_pairs, shift)


def _ratio(num: FloatArray, den: FloatArray) -> FloatArray:
    out = np.full(den.shape, np.nan)
    np.divide(num, den, out=out, where=den > 0.0)
    return out


def utility(summary: PairSummary, draws: Draws) -> Utility:
    """Utility W_alt - W_ref with integer pooled ratios and three SNR estimators over shared site draws.

    Row 0 of each replicate array is the full-sample estimate; undefined statistics are NaN.
    """
    tables = summary.tables
    s = summary.positions.shape[0]
    if tables.shape != (s, 3, 3):
        raise ValueError("tables must have shape (n_positions, 3, 3)")
    if s == 0 or draws.ndim != 2 or draws.shape[1] != s:
        raise ValueError("draws must have one column per position and at least one position is required")
    credit = np.arange(3, dtype=np.int64)
    pairs = tables.sum(axis=(1, 2))
    ref_halves = (tables.sum(axis=2) * credit).sum(axis=1)
    alt_halves = (tables.sum(axis=1) * credit).sum(axis=1)
    shift = alt_halves - ref_halves
    pair_den = 2.0 * pairs.astype(np.float64)
    w_ref = _ratio(ref_halves.astype(np.float64), pair_den)
    w_alt = _ratio(alt_halves.astype(np.float64), pair_den)
    snr_pairs, snr_shift = summary.snr_pairs, summary.snr_twice_delta
    site_u = _ratio(snr_shift.astype(np.float64), 2.0 * snr_pairs.astype(np.float64))
    stacked = np.concatenate([np.arange(s, dtype=np.uint16)[None, :], draws])
    m = multiplicities(stacked)
    in_defined = np.where(snr_pairs >= 1, site_u, np.nan)
    in_filtered = np.where(snr_pairs >= _MIN_SNR_PAIRS, site_u, np.nan)
    stats = (
        ordered_mean((w_alt - w_ref)[stacked]),
        _ratio((m @ shift).astype(np.float64), 2.0 * (m @ pairs).astype(np.float64)),
        ordered_mean(in_defined[stacked]),
        _ratio((m @ snr_shift).astype(np.float64), 2.0 * (m @ snr_pairs).astype(np.float64)),
        ordered_mean(in_filtered[stacked]),
    )
    ivs = tuple(interval(float(v[0]), v[1:], s) for v in stats)
    return Utility(
        utility=ivs[0],
        pooled=ivs[1],
        equal_site_defined=ivs[2],
        pair_weighted=ivs[3],
        filtered_ge_min_pairs=ivs[4],
        transitions=tables.sum(axis=0),
        defined=int((snr_pairs >= 1).sum()),
        qualifying=int((snr_pairs >= _MIN_SNR_PAIRS).sum()),
        pairs_snr=int(snr_pairs.sum()),
    )


def shortlist(
    ids: Sequence[str],
    scores: FloatArray,
    y: FloatArray,
    weights: IntArray,
    k: int,
    *,
    deduplicate: bool,
) -> FloatArray:
    """Mean outcome of the top-k variants by (-score, id) for each weight row.

    Deduplicated: the first k distinct variants of positive weight, correctly rounded sum over k; NaN if fewer exist.
    Weighted: mass W k / N taken in rank order with a fractional boundary item, divided by that mass.
    """
    aligned = weights.dtype == np.int64 and weights.ndim == 2 and weights.shape[1] == len(ids)
    if not aligned or weights.min(initial=0) < 0:
        raise ValueError("weights must be a nonnegative int64 array of shape (n_rows, n_ids)")
    rank = _shortlist.order(ids, scores, y, k)
    values = y[rank]
    ranked = weights[:, rank]
    if deduplicate:
        return _shortlist.distinct(values, ranked, k)[0]
    return _shortlist.weighted(values, ranked, k)


def rank_auc(scores: FloatArray, positive: NDArray[np.bool_]) -> float:
    """P(score_pos > score_neg) + P(tie) / 2 via midranks; NaN unless both classes are present."""
    if positive.dtype != np.bool_:
        raise ValueError("positive must be a bool array")
    if scores.ndim != 1 or positive.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("scores must be finite and match positive in shape")
    n1 = int(positive.sum())
    n0 = scores.shape[0] - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    midrank = (np.cumsum(counts) - counts) + 0.5 * (counts + 1.0)
    rank_sum = float(np.add.accumulate(midrank[inverse][positive])[-1])
    return float((rank_sum - 0.5 * n1 * (n1 + 1.0)) / (n1 * n0))


def factorial(ll: FloatArray) -> FloatArray:
    """Columns FACTORIAL_COLUMNS of NLL = -LL for arms (A, B, C, D) in each row.

    excess_total = D - A, excess_compute = C - A, route_fwd = D - C, route_pure = B - A,
    interaction_nll = route_fwd - route_pure.
    """
    if ll.ndim != 2 or ll.shape[1] != 4 or ll.dtype != np.float64:
        raise ValueError("ll must be a float64 array of shape (n, 4)")
    a, b, c, d = (-ll).T
    return np.stack([d - a, c - a, d - c, b - a, (d - c) - (b - a)], axis=1)


def telescope(chain: FloatArray) -> FloatArray:
    """Adjacent differences of an ordered chain with the closure residual sum(diff) - (last - first) as last column."""
    if chain.ndim != 2 or chain.shape[1] not in (4, 5) or chain.dtype != np.float64:
        raise ValueError("chain must be a float64 array of shape (n, 4) or (n, 5)")
    if not np.isfinite(chain).all():
        raise ValueError("chain must be finite")
    diff = np.diff(chain, axis=1)
    residual = np.add.accumulate(diff, axis=1)[:, -1] - (chain[:, -1] - chain[:, 0])
    if not (np.abs(residual) < _CLOSURE).all():
        raise ValueError("telescoping residual exceeds 1e-12")
    return np.concatenate([diff, residual[:, None]], axis=1)
