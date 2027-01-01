"""Retrospective comparison of top-k shortlists from two scorings of one variant universe."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from progen3_moe import _shortlist
from progen3_moe.resampling import interval, multiplicities
from progen3_moe.types import Draws, FloatArray, IntArray, Interval


@dataclass(frozen=True, slots=True)
class Selection:
    """Full-sample turnover and site-bootstrap summaries of shortlist overlap and mean-outcome difference."""

    turnover: int
    jaccard: Interval
    weighted: Interval
    deduplicated: Interval


def _arm(
    ids: Sequence[str],
    scores: FloatArray,
    outcome: FloatArray,
    counts: IntArray,
    inverse: IntArray,
    k: int,
) -> tuple[FloatArray, FloatArray, NDArray[np.bool_]]:
    """Row-wise weighted and distinct shortlist means, and the distinct membership in input order."""
    order = _shortlist.order(ids, scores, outcome, k)
    ranked = outcome[order]
    weights = counts[:, inverse[order]]
    means = _shortlist.weighted(ranked, weights, k)
    distinct, picked = _shortlist.distinct(ranked, weights, k)
    members = np.empty_like(picked)
    members[:, order] = picked
    return means, distinct, members


def _summary(rows: FloatArray, n_units: int) -> Interval:
    """Interval with the first row as estimate and the remaining rows as replicates."""
    return interval(float(rows[0]), rows[1:], n_units)


def compare_shortlists(
    ids: Sequence[str],
    reference: FloatArray,
    arm: FloatArray,
    outcome: FloatArray,
    site: IntArray,
    draws: Draws,
    k: int = 50,
) -> Selection:
    """Turnover k - |A ∩ R|. Jaccard |A ∩ R| / |A ∪ R| over distinct variants with nonzero site counts.
    Outcome differences are arm minus reference on shared draws. Point estimates use unit counts,
    intervals use repeated sampled sites. A site may hold many variants.
    """
    if site.dtype != np.int64 or site.shape != (len(ids),) or site.size == 0:
        raise ValueError("site must be a nonempty int64 vector aligned with ids")
    sites, inverse = np.unique(site, return_inverse=True)
    if draws.ndim != 2 or draws.shape[1] != sites.size:
        raise ValueError("draws width must equal the number of distinct sites")
    if type(k) is not int or not 1 <= k <= site.size:
        raise ValueError("k must be an int in [1, number of observations]")
    n_units = int(sites.size)
    ones = np.ones((1, sites.size), dtype=np.int64)
    counts = np.vstack((ones, multiplicities(draws)))
    arm_weighted, arm_distinct, in_arm = _arm(ids, arm, outcome, counts, inverse, k)
    ref_weighted, ref_distinct, in_reference = _arm(ids, reference, outcome, counts, inverse, k)
    shared = (in_arm & in_reference).sum(axis=1)
    full = in_arm.sum(axis=1) == k
    overlap = np.full(counts.shape[0], np.nan)
    overlap[full] = shared[full] / (2 * k - shared[full])
    return Selection(
        turnover=k - int(shared[0]),
        jaccard=_summary(overlap, n_units),
        weighted=_summary(arm_weighted - ref_weighted, n_units),
        deduplicated=_summary(arm_distinct - ref_distinct, n_units),
    )


@dataclass(frozen=True, slots=True)
class AssaySelection:
    """Point shortlist difference, site-range contributions and site-bootstrap percentile intervals."""

    turnover: int
    max_same_site: int
    min_cross_site: int
    g_contribution: float
    hvr_contribution: float
    estimate: float
    quantile_low: float
    quantile_high: float
    dedup_low: float
    dedup_high: float
    valid_dedup: int

    @property
    def excludes_point(self) -> bool:
        """True when the estimate lies strictly outside the closed deduplicated interval."""
        return self.estimate < self.dedup_low or self.estimate > self.dedup_high


def _top(order: IntArray, k: int) -> NDArray[np.bool_]:
    """Input-order membership mask of the first k ranked variants."""
    mask = np.zeros(order.size, dtype=np.bool_)
    mask[order[:k]] = True
    return mask


def _distinct_mean(ranked: FloatArray, w: IntArray, k: int) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Per-draw mean of the first k ranked variants with w > 0, and whether k such variants exist."""
    present = w > 0
    first = present & (np.cumsum(present, axis=1) <= k)
    full = first.sum(axis=1) == k
    rows = first[full]
    means = np.full(w.shape[0], np.nan)
    means[full] = np.mean(np.broadcast_to(ranked, rows.shape)[rows].reshape(-1, k), axis=1)
    return means, full


def _matched_mean(ranked: FloatArray, w: IntArray, k: int) -> FloatArray:
    """Mean over the leading mass k * sum(w) / n of the weighted rank-ordered outcomes."""
    width = k * w.sum(axis=1) / w.shape[1]
    take = np.clip(width[:, None] - (np.cumsum(w, axis=1) - w), 0, w)
    mean: FloatArray = np.vecdot(ranked, np.ascontiguousarray(take)) / width
    return mean


def assay_shortlist(
    ids: Sequence[str],
    reference: FloatArray,
    arm: FloatArray,
    outcome: FloatArray,
    site: IntArray,
    draws: Draws,
    k: int = 50,
) -> AssaySelection:
    """Arm-minus-reference top-k mean outcome with percentile intervals on shared site draws.
    Matched-mass means use a rank-ordered dot product rather than the weighted reduction of
    compare_shortlists. Deduplicated means skip draws with fewer than k distinct variants."""
    if site.dtype != np.int64 or site.shape != (len(ids),) or not ((site >= 2) & (site <= 188)).all():
        raise ValueError("site must be an int64 vector aligned with ids with values in 2..188")
    order_arm = _shortlist.order(ids, arm, outcome, k)
    order_ref = _shortlist.order(ids, reference, outcome, k)
    sites, inverse = np.unique(site, return_inverse=True)
    if draws.ndim != 2 or draws.shape[1] != sites.size:
        raise ValueError("draws width must equal the number of distinct sites")
    counts = multiplicities(draws)[:, inverse]
    in_arm, in_ref = _top(order_arm, k), _top(order_ref, k)
    entrants, exits = in_arm & ~in_ref, in_ref & ~in_arm
    turnover = int(entrants.sum())
    gained, lost = (np.bincount(site[m], minlength=189) for m in (entrants, exits))
    same = int(np.minimum(gained, lost).sum())
    in_g = site <= 166
    net_g = outcome[entrants & in_g].sum() - outcome[exits & in_g].sum()
    net_hvr = outcome[entrants & ~in_g].sum() - outcome[exits & ~in_g].sum()
    ranked_arm, ranked_ref = outcome[order_arm], outcome[order_ref]
    w_arm, w_ref = counts[:, order_arm], counts[:, order_ref]
    mean_arm, full_arm = _distinct_mean(ranked_arm, w_arm, k)
    mean_ref, full_ref = _distinct_mean(ranked_ref, w_ref, k)
    valid = full_arm & full_ref
    if not valid.any():
        raise ValueError("no draw holds k distinct variants in both shortlists")
    matched = _matched_mean(ranked_arm, w_arm, k) - _matched_mean(ranked_ref, w_ref, k)
    q_low, q_high = np.quantile(matched, [0.025, 0.975], method="linear")
    d_low, d_high = np.quantile((mean_arm - mean_ref)[valid], [0.025, 0.975], method="linear")
    return AssaySelection(
        turnover=turnover,
        max_same_site=same,
        min_cross_site=turnover - same,
        g_contribution=float(net_g) / k,
        hvr_contribution=float(net_hvr) / k,
        estimate=float(np.mean(ranked_arm[:k]) - np.mean(ranked_ref[:k])),
        quantile_low=float(q_low),
        quantile_high=float(q_high),
        dedup_low=float(d_low),
        dedup_high=float(d_high),
        valid_dedup=int(valid.sum()),
    )
