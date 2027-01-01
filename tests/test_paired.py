"""Known-answer tests for within-site concordance, rank correlation and site resampling."""

import math
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.paired import SiteStatistics, site_interval, within_sites
from progen3_moe.types import Draws, FloatArray, IntArray, Interval

NAN = math.nan


def _sign(a: float, b: float) -> int:
    return (a > b) - (a < b)


def _midranks(a: list[float]) -> list[float]:
    return [1 + sum(b < x for b in a) + 0.5 * (sum(b == x for b in a) - 1) for x in a]


def _oracle(y: list[float], s: list[float]) -> tuple[int, float, float]:
    """Unequal-outcome pair count, half-credit concordance and midrank Pearson correlation, enumerated."""
    pairs = twice = 0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] != y[j]:
                pairs += 1
                twice += 1 + _sign(s[i], s[j]) * _sign(y[i], y[j])
    rx, ry = _midranks(y), _midranks(s)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sxx, syy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    w = twice / (2 * pairs) if pairs else NAN
    rho = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else NAN
    return pairs, w, rho


def _expected(
    positions: IntArray, outcomes: FloatArray, scores: FloatArray, kept: list[int]
) -> tuple[list[int], list[list[float]], list[list[float]]]:
    pairs: list[int] = []
    w: list[list[float]] = []
    rho: list[list[float]] = []
    for p in kept:
        mask = positions == p
        rows = [_oracle(outcomes[mask].tolist(), scores[mask, a].tolist()) for a in range(scores.shape[1])]
        pairs.append(rows[0][0])
        w.append([r[1] for r in rows])
        rho.append([r[2] for r in rows])
    return pairs, w, rho


def _assert_stats(
    res: SiteStatistics,
    positions: list[int],
    sizes: list[int],
    pairs: list[int],
    w: list[list[float]],
    rho: list[list[float]],
) -> None:
    for field in (res.positions, res.sizes, res.pairs):
        assert field.dtype == np.int64
    assert res.concordance.dtype == res.spearman.dtype == np.float64
    np.testing.assert_array_equal(res.positions, positions)
    np.testing.assert_array_equal(res.sizes, sizes)
    np.testing.assert_array_equal(res.pairs, pairs)
    np.testing.assert_array_equal(res.concordance, np.array(w, dtype=np.float64))
    np.testing.assert_array_equal(res.spearman, np.array(rho, dtype=np.float64))


def test_unsorted_unequal_groups_pad_and_drop_small_sites() -> None:
    rng = np.random.default_rng(7)
    positions = rng.permutation(np.repeat(np.array([7, 3, 5], dtype=np.int64), [12, 10, 9]))
    outcomes = rng.integers(0, 4, positions.size).astype(np.float64)
    scores = rng.integers(0, 3, (positions.size, 3)).astype(np.float64)
    frozen = (positions.copy(), outcomes.copy(), scores.copy())
    sizes = {3: 10, 5: 9, 7: 12}
    for kwargs, kept in (({}, [3, 7]), ({"min_size": 12}, [7]), ({"min_size": 9}, [3, 5, 7])):
        res = within_sites(positions, outcomes, scores, **kwargs)
        pairs, w, rho = _expected(positions, outcomes, scores, kept)
        _assert_stats(res, kept, [sizes[p] for p in kept], pairs, w, rho)
    for before, after in zip(frozen, (positions, outcomes, scores), strict=True):
        np.testing.assert_array_equal(before, after)


def test_assay_ties_are_excluded_and_model_ties_get_half_credit() -> None:
    outcomes = np.array([0.0, 0.0, 1.0, 1.0])
    arms = np.array([[0, 0, 1, 1], [2, 2, 2, 2], [1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.float64)
    res = within_sites(np.zeros(4, dtype=np.int64), outcomes, arms.T, min_size=4)
    _assert_stats(res, [0], [4], [4], [[1.0, 0.5, 0.0, 0.5]], [[1.0, NAN, -1.0, 0.0]])


def test_constant_outcome_and_constant_score_are_undefined_not_zero() -> None:
    positions = np.repeat(np.array([0, 1], dtype=np.int64), 4)
    outcomes = np.array([5.0, 5.0, 5.0, 5.0, 0.0, 1.0, 2.0, 3.0])
    scores = np.array([[0, 1, 2, 3, 0, 1, 2, 3], [1] * 8, [0, 1, 2, 3, 3, 2, 1, 0]], dtype=np.float64).T
    res = within_sites(positions, outcomes, scores, min_size=4)
    _assert_stats(
        res, [0, 1], [4, 4], [0, 6], [[NAN, NAN, NAN], [1.0, 0.5, 0.0]], [[NAN, NAN, NAN], [1.0, NAN, -1.0]]
    )


def test_signs_are_compared_without_overflowing_differences() -> None:
    y = np.array([-1.5e308, 1.5e308, -1.0, 2.0])
    scores = np.stack([y, -y], axis=1)
    with np.errstate(over="raise", invalid="raise"):
        res = within_sites(np.zeros(4, dtype=np.int64), y, scores, min_size=4)
    _assert_stats(res, [0], [4], [6], [[1.0, 0.0]], [[1.0, -1.0]])


def test_within_site_rank_differs_from_pooled_rank() -> None:
    positions = np.repeat(np.array([0, 1], dtype=np.int64), 4)
    outcomes = np.array([1.0, 2.0, 3.0, 4.0, 11.0, 12.0, 13.0, 14.0])
    scores = np.array([[101.0, 102.0, 103.0, 104.0, 1.0, 2.0, 3.0, 4.0]]).T
    res = within_sites(positions, outcomes, scores, min_size=4)
    _assert_stats(res, [0, 1], [4, 4], [6, 6], [[1.0], [1.0]], [[1.0], [1.0]])
    assert _oracle(outcomes.tolist(), scores[:, 0].tolist())[2] < -0.5


@dataclass(frozen=True, slots=True, eq=False)
class _SiteCase:
    positions: NDArray[np.generic]
    outcomes: NDArray[np.generic]
    scores: NDArray[np.generic]
    min_size: int = 10


_BASE = _SiteCase(
    np.zeros(10, dtype=np.int64),
    np.arange(10, dtype=np.float64),
    np.arange(20, dtype=np.float64).reshape(10, 2),
)
_BAD_SITES = {
    "positions_float": replace(_BASE, positions=_BASE.positions.astype(np.float64)),
    "positions_int32": replace(_BASE, positions=_BASE.positions.astype(np.int32)),
    "positions_2d": replace(_BASE, positions=_BASE.positions.reshape(10, 1)),
    "empty": _SiteCase(_BASE.positions[:0], _BASE.outcomes[:0], _BASE.scores[:0]),
    "outcomes_float32": replace(_BASE, outcomes=_BASE.outcomes.astype(np.float32)),
    "outcomes_short": replace(_BASE, outcomes=_BASE.outcomes[:9]),
    "outcomes_nan": replace(_BASE, outcomes=np.where(_BASE.outcomes == 3, np.nan, _BASE.outcomes)),
    "outcomes_inf": replace(_BASE, outcomes=np.where(_BASE.outcomes == 3, np.inf, _BASE.outcomes)),
    "scores_1d": replace(_BASE, scores=_BASE.scores[:, 0]),
    "scores_float32": replace(_BASE, scores=_BASE.scores.astype(np.float32)),
    "scores_no_arms": replace(_BASE, scores=_BASE.scores[:, :0]),
    "scores_nan": replace(_BASE, scores=np.where(_BASE.scores == 5, np.nan, _BASE.scores)),
    "scores_inf": replace(_BASE, scores=np.where(_BASE.scores == 5, -np.inf, _BASE.scores)),
    "scores_short": replace(_BASE, scores=_BASE.scores[:9]),
    "min_size_one": replace(_BASE, min_size=1),
    "no_eligible_group": replace(_BASE, min_size=11),
}


@pytest.mark.parametrize("case", list(_BAD_SITES.values()), ids=list(_BAD_SITES))
def test_within_sites_rejects_malformed_data(case: _SiteCase) -> None:
    with pytest.raises(ValueError):
        within_sites(
            cast(IntArray, case.positions),
            cast(FloatArray, case.outcomes),
            cast(FloatArray, case.scores),
            min_size=case.min_size,
        )


def _draws(rows: list[list[int]]) -> Draws:
    return np.array(rows, dtype=np.uint16)


def _seq_mean(values: list[float]) -> float:
    total, count = 0.0, 0
    for v in values:
        if math.isfinite(v):
            total += v
            count += 1
    return total / count if count else NAN


def _seq_std(valid: list[float]) -> float:
    mu = _seq_mean(valid)
    squares = 0.0
    for v in valid:
        squares += (v - mu) ** 2
    return math.sqrt(squares / (len(valid) - 1))


def _quantile7(y: list[float], q: float) -> float:
    j = (len(y) - 1) * q
    i = math.floor(j)
    return y[i] + (y[math.ceil(j)] - y[i]) * (j - i)


def _check_interval(diff: list[float], rows: list[list[int]]) -> Interval:
    iv = site_interval(np.array(diff, dtype=np.float64), _draws(rows))
    means = [_seq_mean([diff[k] for k in row]) for row in rows]
    valid = sorted(m for m in means if not math.isnan(m))
    np.testing.assert_array_equal(iv.estimate, _seq_mean(diff))
    assert (iv.n_boot, iv.n_valid_draws, iv.n_degenerate_draws, iv.n_units) == (
        len(rows),
        len(valid),
        len(rows) - len(valid),
        len(diff),
    )
    se = _seq_std(valid) if len(valid) > 1 else NAN
    low, high = (_quantile7(valid, 0.025), _quantile7(valid, 0.975)) if valid else (NAN, NAN)
    np.testing.assert_array_equal([iv.se, iv.ci_low, iv.ci_high], [se, low, high])
    return iv


def test_interval_preserves_duplicated_sites_and_counts_unsupported_draws() -> None:
    diff = [1.0, 3.0, NAN]
    rows = [[0, 1, 2], [2, 2, 2], [0, 0, 2], [1, 1, 1], [0, 0, 0]]
    iv = _check_interval(diff, rows)
    assert iv.estimate == 2.0
    assert (iv.n_valid_draws, iv.n_degenerate_draws) == (4, 1)


def test_interval_with_every_site_undefined_is_nan_with_counts() -> None:
    iv = _check_interval([NAN, NAN], [[0, 1], [1, 1], [0, 0]])
    assert all(math.isnan(x) for x in (iv.estimate, iv.se, iv.ci_low, iv.ci_high))
    assert (iv.n_valid_draws, iv.n_degenerate_draws) == (0, 3)


def test_interval_accumulates_left_to_right_where_order_changes_the_sum() -> None:
    diff = [1e16, 1.0, -1e16, 1.0]
    assert _seq_mean(diff) == 0.25 and _seq_mean(sorted(diff)) == 0.0
    iv = _check_interval(diff, [[0, 1, 2, 3], [0, 2, 1, 3], [3, 1, 0, 2], [1, 3, 0, 2]])
    assert iv.estimate == 0.25

    wide = [1e16, 1.0, -1e16, 1.0] * 2
    assert _seq_mean(wide) == 0.125
    assert float(np.nanmean(np.array(wide, dtype=np.float64))) == 0.0
    identity = list(range(8))
    repeats = [[0, 1, 2, 3, 0, 1, 2, 3], [4, 5, 6, 7, 4, 5, 6, 7]]
    rows = [identity, identity, *repeats, [0, 2, 1, 3, 4, 6, 5, 7]]
    wide_iv = _check_interval(wide, rows)
    assert wide_iv.estimate == 0.125
    assert (wide_iv.n_valid_draws, wide_iv.n_degenerate_draws) == (5, 0)


def test_interval_with_one_valid_draw_has_endpoints_but_no_se() -> None:
    iv = _check_interval([2.0, NAN, NAN], [[0, 1, 1], [1, 1, 2], [2, 1, 2]])
    assert (iv.n_boot, iv.n_valid_draws, iv.n_degenerate_draws, iv.n_units) == (3, 1, 2, 3)
    assert iv.estimate == 2.0 and iv.ci_low == 2.0 and iv.ci_high == 2.0
    assert math.isnan(iv.se)


def test_paired_change_in_utility_is_taken_per_site() -> None:
    positions = np.repeat(np.array([0, 1, 2], dtype=np.int64), 4)
    outcomes = np.tile(np.arange(4, dtype=np.float64), 3)
    rising, swapped, falling, flat = [0, 1, 2, 3], [0, 1, 3, 2], [3, 2, 1, 0], [1, 1, 1, 1]
    sites = (
        [rising, swapped, rising, rising],
        [flat, rising, rising, rising],
        [falling, rising, rising, rising],
    )
    scores = np.concatenate([np.array(s, dtype=np.float64).T for s in sites])
    rho = within_sites(positions, outcomes, scores, min_size=4).spearman
    diff = (rho[:, 0] - rho[:, 1]) - (rho[:, 2] - rho[:, 3])
    np.testing.assert_array_equal(diff, [1.0 - 0.8, NAN, -2.0])
    iv = site_interval(diff, _draws([[0, 1, 2], [2, 2, 0]]))
    assert iv.estimate == ((1.0 - 0.8) - 2.0) / 2.0
    assert (iv.n_valid_draws, iv.n_degenerate_draws, iv.n_units) == (2, 0, 3)
    mean = np.nanmean(rho, axis=0)
    pooled = (mean[0] - mean[1]) - (mean[2] - mean[3])
    assert abs(iv.estimate - pooled) > 0.03


@dataclass(frozen=True, slots=True, eq=False)
class _IntervalCase:
    difference: NDArray[np.generic]
    draws: NDArray[np.generic]


_DIFF = np.array([1.0, 2.0, 3.0])
_DRAWS = np.array([[0, 1, 2], [2, 2, 1]], dtype=np.uint16)
_BAD_INTERVALS = {
    "difference_float32": _IntervalCase(_DIFF.astype(np.float32), _DRAWS),
    "difference_2d": _IntervalCase(_DIFF.reshape(3, 1), _DRAWS),
    "difference_inf": _IntervalCase(np.array([1.0, np.inf, 3.0]), _DRAWS),
    "difference_neg_inf": _IntervalCase(np.array([1.0, -np.inf, 3.0]), _DRAWS),
    "draws_int64": _IntervalCase(_DIFF, _DRAWS.astype(np.int64)),
    "draws_1d": _IntervalCase(_DIFF, _DRAWS[0]),
    "draws_no_rows": _IntervalCase(_DIFF, _DRAWS[:0]),
    "draws_wrong_width": _IntervalCase(_DIFF, _DRAWS[:, :2]),
    "draws_out_of_bounds": _IntervalCase(_DIFF, np.array([[0, 1, 3]], dtype=np.uint16)),
}


@pytest.mark.parametrize("case", list(_BAD_INTERVALS.values()), ids=list(_BAD_INTERVALS))
def test_site_interval_rejects_malformed_data(case: _IntervalCase) -> None:
    with pytest.raises(ValueError):
        site_interval(cast(FloatArray, case.difference), cast(Draws, case.draws))
