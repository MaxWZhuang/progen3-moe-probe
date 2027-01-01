import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from progen3_moe.metrics import (
    FACTORIAL_COLUMNS,
    factorial,
    pair_summary,
    rank_auc,
    shortlist,
    telescope,
    utility,
)
from progen3_moe.resampling import (
    draw_sites,
    interval,
)
from progen3_moe.types import (
    FloatArray,
    IntArray,
    Interval,
    PairSummary,
)

Oracle = list[tuple[int, list[list[int]], int, int]]
_FIXTURES = Path(__file__).parent / "fixtures"
_INTERVAL_FIELDS = ("estimate", "se", "ci_low", "ci_high", "n_boot", "n_valid_draws", "n_degenerate_draws", "n_units")


def _f(*values: float) -> FloatArray:
    return np.array(values, dtype=np.float64)


def _credit(si: float, sj: float, yi: float, yj: float) -> int:
    product = (si - sj) * (yi - yj)
    return 2 if product > 0 else (1 if product == 0 else 0)


def _oracle(
    positions: IntArray, y: FloatArray, ref: FloatArray, alt: FloatArray, sigma: FloatArray, min_size: int
) -> Oracle:
    out: Oracle = []
    for site in sorted(set(positions.tolist())):
        idx = [i for i in range(len(y)) if positions[i] == site]
        if len(idx) < min_size:
            continue
        table = [[0] * 3 for _ in range(3)]
        pairs = shift = 0
        for a, i in enumerate(idx):
            for j in idx[a + 1 :]:
                if y[i] == y[j]:
                    continue
                cr = _credit(ref[i], ref[j], y[i], y[j])
                ca = _credit(alt[i], alt[j], y[i], y[j])
                table[cr][ca] += 1
                if sigma[i] > 0 and sigma[j] > 0 and abs(y[i] - y[j]) > 2.0 * math.sqrt(sigma[i] ** 2 + sigma[j] ** 2):
                    pairs += 1
                    shift += ca - cr
        out.append((int(site), table, pairs, shift))
    return out


def _dataset(seed: int, n: int) -> tuple[IntArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    rng = np.random.default_rng(seed)
    positions = rng.integers(0, 4, size=n, dtype=np.int64)
    outcomes = rng.integers(0, 4, size=n).astype(np.float64)
    ref = rng.integers(0, 5, size=n).astype(np.float64)
    alt = rng.integers(0, 5, size=n).astype(np.float64)
    sigma = rng.uniform(0.05, 0.3, size=n)
    return positions, outcomes, ref, alt, sigma


def _mean(values: list[float]) -> float:
    total = 0.0
    for v in values:
        total += v
    return total / len(values) if values else math.nan


def _stats(sites: Oracle, row: list[int]) -> tuple[float, float, float, float, float]:
    w_ref: list[float] = []
    w_alt: list[float] = []
    u_defined: list[float] = []
    u_filtered: list[float] = []
    p_total = d_total = s_total = q_total = 0
    for site in row:
        _, table, pairs, shift = sites[site]
        p = sum(map(sum, table))
        ref_h = sum(r * table[r][c] for r in range(3) for c in range(3))
        alt_h = sum(c * table[r][c] for r in range(3) for c in range(3))
        p_total += p
        d_total += alt_h - ref_h
        s_total += shift
        q_total += pairs
        if p:
            w_ref.append(ref_h / (2.0 * p))
            w_alt.append(alt_h / (2.0 * p))
        if pairs >= 1:
            u_defined.append(shift / (2.0 * pairs))
        if pairs >= 10:
            u_filtered.append(shift / (2.0 * pairs))
    util = _mean(w_alt) - _mean(w_ref)
    pooled = d_total / (2.0 * p_total) if p_total else math.nan
    weighted = s_total / (2.0 * q_total) if q_total else math.nan
    return util, pooled, _mean(u_defined), weighted, _mean(u_filtered)


def _same(got: Interval, want: Interval) -> None:
    assert got.n_boot == want.n_boot
    assert got.n_valid_draws == want.n_valid_draws
    assert got.n_degenerate_draws == want.n_degenerate_draws
    assert got.n_units == want.n_units
    for name in ("estimate", "se", "ci_low", "ci_high"):
        assert getattr(got, name) == pytest.approx(getattr(want, name), abs=1e-12, nan_ok=True)


def _identical(got: Interval, want: Mapping[str, float]) -> None:
    for name in _INTERVAL_FIELDS:
        assert getattr(got, name) == want[name]


def test_frozen_site_summary() -> None:
    rows = np.asarray(json.loads((_FIXTURES / "sites.json").read_text(encoding="utf-8"))["rows"], dtype=np.float64)
    summary = PairSummary(
        rows[:, 0].astype(np.int64),
        rows[:, 2:11].astype(np.int64).reshape(-1, 3, 3),
        rows[:, 12].astype(np.int64),
        rows[:, 13].astype(np.int64),
    )
    frozen = json.loads((_FIXTURES / "utility.json").read_text(encoding="utf-8"))["summaries"]
    got = utility(summary, draw_sites(167))
    _identical(got.utility, frozen["utility"])
    _identical(got.pooled, frozen["pooled"])
    _identical(got.equal_site_defined, frozen["equal_site_defined"])
    _identical(got.pair_weighted, frozen["pair_weighted"])
    _identical(got.filtered_ge_min_pairs, frozen["filtered_ge_min_pairs"])
    _identical(utility(summary, draw_sites(167, n_boot=5000)).utility, frozen["utility_5000"])


def test_pair_summary_hand_worked_tables_and_snr() -> None:
    positions = np.array([8, 3, 8, 3, 3], dtype=np.int64)
    got = pair_summary(
        positions,
        _f(0, 0, 1, 1, 1),
        _f(1, 0, 1, 1, 2),
        _f(0, 2, 1, 1, 0),
        _f(0.1, 0.1, 0.1, 0.1, 0.1),
        min_size=2,
    )
    want = np.zeros((2, 3, 3), dtype=np.int64)
    want[0, 2, 0] = 2
    want[1, 1, 2] = 1
    assert got.positions.tolist() == [3, 8]
    assert np.array_equal(got.tables, want)
    assert got.snr_pairs.tolist() == [2, 1]
    assert got.snr_twice_delta.tolist() == [-4, 1]


def test_pair_summary_strict_snr_threshold_and_invalid_sigma() -> None:
    positions = np.array([0, 0], dtype=np.int64)
    zero = _f(0, 0)

    def snr(gap: float, sigma: FloatArray) -> int:
        return int(pair_summary(positions, _f(0, gap), zero, zero, sigma, 2).snr_pairs[0])

    assert snr(10.0, _f(3, 4)) == 0
    assert snr(10.5, _f(3, 4)) == 1
    for bad in (_f(0, 4), _f(-3, 4), _f(math.nan, 4), _f(math.inf, 4)):
        assert snr(100.0, bad) == 0


def test_pair_summary_keeps_sites_without_pairs_and_drops_small_sites() -> None:
    positions = np.array([1, 1, 2], dtype=np.int64)
    got = pair_summary(positions, _f(1, 1, 5), _f(0, 1, 2), _f(0, 1, 2), _f(1, 1, 1), min_size=2)
    assert got.positions.tolist() == [1]
    assert not got.tables.any()
    assert got.snr_pairs.tolist() == [0]
    none = pair_summary(positions, _f(1, 1, 5), _f(0, 1, 2), _f(0, 1, 2), _f(1, 1, 1), min_size=3)
    assert none.positions.shape == (0,)
    assert none.tables.shape == (0, 3, 3)


def test_pair_summary_matches_brute_force_with_assay_and_score_ties() -> None:
    positions, y, ref, alt, sigma = _dataset(7, 160)
    got = pair_summary(positions, y, ref, alt, sigma, min_size=3)
    want = _oracle(positions, y, ref, alt, sigma, 3)
    assert got.positions.tolist() == [w[0] for w in want]
    assert np.array_equal(got.tables, np.array([w[1] for w in want], dtype=np.int64))
    assert got.snr_pairs.tolist() == [w[2] for w in want]
    assert got.snr_twice_delta.tolist() == [w[3] for w in want]


def test_pair_summary_rejects_malformed_inputs() -> None:
    ok = _f(0, 1)
    with pytest.raises(ValueError):
        pair_summary(np.array([0, 0], dtype=np.int32), ok, ok, ok, ok, 1)
    with pytest.raises(ValueError):
        pair_summary(np.array([0, 0], dtype=np.int64), ok, ok, _f(0), ok, 1)
    with pytest.raises(ValueError):
        pair_summary(np.array([0, 0], dtype=np.int64), _f(0, math.nan), ok, ok, ok, 1)


def test_pair_arrays_use_identity() -> None:
    tables = np.zeros((2, 3, 3), dtype=np.int64)
    tables[[0, 1], [2, 1], [0, 2]] = (2, 1)
    positions, pairs, delta = np.array([[3, 8], [2, 1], [-4, 1]], dtype=np.int64)
    parts = (positions, tables, pairs, delta)
    first = PairSummary(*parts)
    shared = PairSummary(*parts)
    copied = PairSummary(*(part.copy() for part in parts))
    for other in (shared, copied):
        np.testing.assert_array_equal(other.positions, first.positions)
        np.testing.assert_array_equal(other.tables, first.tables)
        np.testing.assert_array_equal(other.snr_pairs, first.snr_pairs)
        np.testing.assert_array_equal(other.snr_twice_delta, first.snr_twice_delta)
        assert (first == other) is False
        assert (first != other) is True


def test_utility_hand_worked_values() -> None:
    tables = np.zeros((2, 3, 3), dtype=np.int64)
    tables[0, 2, 0] = 2
    tables[1, 1, 2] = 1
    summary = PairSummary(
        np.array([3, 8], dtype=np.int64),
        tables,
        np.array([2, 1], dtype=np.int64),
        np.array([-4, 1], dtype=np.int64),
    )
    draws = np.array([[0, 0], [1, 1], [0, 1]], dtype=np.uint16)
    got = utility(summary, draws)
    assert got.utility.estimate == -0.25
    assert got.utility.se == pytest.approx(0.75, abs=1e-12)
    assert got.utility.ci_low == pytest.approx(-0.9625, abs=1e-12)
    assert got.utility.ci_high == pytest.approx(0.4625, abs=1e-12)
    assert got.utility.n_units == 2
    assert got.pooled.estimate == -0.5
    assert got.equal_site_defined.estimate == -0.25
    assert got.pair_weighted.estimate == -0.5
    assert got.pair_weighted.n_valid_draws == 3
    assert math.isnan(got.filtered_ge_min_pairs.estimate)
    assert got.filtered_ge_min_pairs.n_valid_draws == 0
    assert got.filtered_ge_min_pairs.n_degenerate_draws == 3
    expected = np.zeros((3, 3), dtype=np.int64)
    expected[2, 0] = 2
    expected[1, 2] = 1
    assert np.array_equal(got.transitions, expected)
    assert (got.defined, got.qualifying, got.pairs_snr) == (2, 0, 3)


def test_utility_matches_brute_force_over_shared_draws() -> None:
    positions, y, ref, alt, sigma = _dataset(11, 200)
    summary = pair_summary(positions, y, ref, alt, sigma, min_size=3)
    sites = _oracle(positions, y, ref, alt, sigma, 3)
    s = len(sites)
    draws = draw_sites(s, n_boot=30)
    got = utility(summary, draws)
    est = _stats(sites, list(range(s)))
    reps = np.array([_stats(sites, row) for row in draws.tolist()], dtype=np.float64)
    fields = (got.utility, got.pooled, got.equal_site_defined, got.pair_weighted, got.filtered_ge_min_pairs)
    for col, field in enumerate(fields):
        _same(field, interval(est[col], reps[:, col], s))
    assert got.qualifying >= 1
    assert got.pairs_snr == sum(site[2] for site in sites)


def test_utility_zero_support_is_undefined() -> None:
    summary = PairSummary(
        np.array([1], dtype=np.int64),
        np.zeros((1, 3, 3), dtype=np.int64),
        np.zeros(1, dtype=np.int64),
        np.zeros(1, dtype=np.int64),
    )
    got = utility(summary, np.zeros((2, 1), dtype=np.uint16))
    for field in (got.utility, got.pooled, got.equal_site_defined, got.pair_weighted, got.filtered_ge_min_pairs):
        assert math.isnan(field.estimate)
        assert field.n_valid_draws == 0
        assert field.n_degenerate_draws == 2
    assert (got.defined, got.qualifying, got.pairs_snr) == (0, 0, 0)
    with pytest.raises(ValueError):
        utility(summary, np.zeros((2, 2), dtype=np.uint16))


_IDS = ["a", "b", "c", "d"]
_SCORES = _f(3, 3, 2, 1)
_OUTCOMES = _f(1, 2, 3, 4)
_WEIGHTS = np.array(
    [[1, 1, 1, 1], [2, 0, 1, 1], [0, 0, 3, 1], [0, 0, 0, 5], [0, 0, 0, 0], [1, 1, 1, 0]],
    dtype=np.int64,
)


def test_shortlist_deduplicated_selects_exact_distinct_variants() -> None:
    got = shortlist(_IDS, _SCORES, _OUTCOMES, _WEIGHTS, 2, deduplicate=True)
    np.testing.assert_array_equal(got, [1.5, 2.0, 3.5, math.nan, math.nan, 1.5])


def test_shortlist_deduplicated_sum_is_correctly_rounded() -> None:
    ids = ["a", "b", "c"]
    scores = _f(3, 2, 1)
    ones = np.ones((1, 3), dtype=np.int64)
    got = shortlist(ids, scores, _f(1e16, 1, -1e16), ones, 3, deduplicate=True)
    assert got[0] == math.fsum([1e16, 1.0, -1e16]) / 3
    rng = np.random.default_rng(13)
    n, k = 12, 4
    names = [f"v{i:02d}" for i in range(n)]
    s = rng.permutation(n).astype(np.float64)
    y = rng.normal(size=n) * 10.0 ** rng.integers(-5, 6, size=n)
    w = rng.integers(0, 3, size=(40, n)).astype(np.int64)
    want = np.full(40, np.nan)
    rank = np.argsort(-s, kind="stable")
    for row in range(40):
        live = [i for i in rank if w[row, i] > 0]
        if len(live) >= k:
            want[row] = math.fsum(float(y[i]) for i in live[:k]) / k
    np.testing.assert_array_equal(shortlist(names, s, y, w, k, deduplicate=True), want)


def test_shortlist_weighted_mass_with_fractional_boundary_and_zero_support() -> None:
    got = shortlist(_IDS, _SCORES, _OUTCOMES, _WEIGHTS, 2, deduplicate=False)
    np.testing.assert_allclose(got, [1.5, 1.0, 3.0, 4.0, math.nan, 4.0 / 3.0], rtol=0, atol=1e-12, equal_nan=True)


def test_shortlist_breaks_score_ties_by_id_independent_of_input_order() -> None:
    perm = np.array([3, 1, 0, 2])
    ids = [_IDS[i] for i in perm]
    for dedup in (True, False):
        want = shortlist(_IDS, _SCORES, _OUTCOMES, _WEIGHTS, 1, deduplicate=dedup)
        got = shortlist(ids, _SCORES[perm], _OUTCOMES[perm], _WEIGHTS[:, perm], 1, deduplicate=dedup)
        np.testing.assert_array_equal(got, want)
    first = shortlist(_IDS, _SCORES, _OUTCOMES, _WEIGHTS[:1], 1, deduplicate=True)
    assert first.tolist() == [1.0]


def test_shortlist_rejects_malformed_inputs() -> None:
    with pytest.raises(ValueError):
        shortlist(["a", "a"], _f(1, 2), _f(1, 2), np.ones((1, 2), dtype=np.int64), 1, deduplicate=True)
    with pytest.raises(ValueError):
        shortlist(_IDS, _SCORES, _OUTCOMES, _WEIGHTS, 5, deduplicate=True)
    with pytest.raises(ValueError):
        shortlist(_IDS, _SCORES, _OUTCOMES, -_WEIGHTS, 2, deduplicate=False)


def test_rank_auc_hand_worked_ties_and_undefined_classes() -> None:
    assert rank_auc(_f(1, 2, 3, 4), np.array([False, False, True, True])) == 1.0
    assert rank_auc(_f(1, 1), np.array([True, False])) == 0.5
    assert rank_auc(_f(1, 2, 2, 3), np.array([False, True, False, True])) == 0.875
    assert math.isnan(rank_auc(_f(1, 2), np.array([True, True])))
    assert math.isnan(rank_auc(_f(1, 2), np.array([False, False])))


def test_rank_auc_matches_pairwise_enumeration() -> None:
    rng = np.random.default_rng(3)
    scores = rng.integers(0, 6, size=40).astype(np.float64)
    positive = rng.random(40) < 0.4
    pos, neg = scores[positive], scores[~positive]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    assert rank_auc(scores, positive) == pytest.approx(float(wins) / (pos.size * neg.size), abs=1e-12)


def test_auc_requires_boolean_labels() -> None:
    """Integer labels would index the midrank vector (giving 2.75 here), so only bool is accepted."""
    scores = _f(4, 3, 2, 1)
    assert rank_auc(scores, np.array([False, False, True, True])) == 0.0
    with pytest.raises(ValueError, match="bool"):
        rank_auc(scores, np.array([0, 0, 1, 1]))


def test_shortlist_rejects_boolean_k() -> None:
    for dedup in (True, False):
        with pytest.raises(ValueError, match="k"):
            shortlist(_IDS, _SCORES, _OUTCOMES, _WEIGHTS, True, deduplicate=dedup)


def test_shortlist_weight_overflow() -> None:
    """Only the weighted method needs representable int64 totals and products."""
    ids, scores, y = ["a", "b"], _f(2, 1), _f(3, 5)
    mass_overflow = np.array([[2**61, 2**61]], dtype=np.int64)
    sum_overflow = np.array([[2**62, 2**62]], dtype=np.int64)
    with pytest.raises(ValueError, match="overflow"):
        shortlist(ids, scores, y, mass_overflow, 2, deduplicate=False)
    with pytest.raises(ValueError, match="overflow"):
        shortlist(ids, scores, y, sum_overflow, 1, deduplicate=False)
    assert shortlist(ids, scores, y, mass_overflow, 2, deduplicate=True).tolist() == [4.0]
    assert shortlist(ids, scores, y, sum_overflow, 1, deduplicate=True).tolist() == [3.0]
    single = np.array([[2**61, 0]], dtype=np.int64)
    assert shortlist(ids, scores, y, single, 1, deduplicate=False).tolist() == [3.0]


def test_factorial_sign_and_hand_worked_values() -> None:
    ll = np.array([[-1.0, -1.5, -1.25, -2.0]], dtype=np.float64)
    np.testing.assert_array_equal(factorial(ll), [[1.0, 0.25, 0.75, 0.5, 0.25]])
    distinct = np.array([[-2.0, -3.0, -5.0, -10.0]], dtype=np.float64)
    out = factorial(distinct)
    np.testing.assert_array_equal(out, [[8.0, 3.0, 5.0, 1.0, 4.0]])
    assert out[0, 0] == out[0, 1] + out[0, 3] + out[0, 4]
    better = np.array([[-2.0, -1.0, -2.0, -1.0]], dtype=np.float64)
    assert factorial(better)[0, 0] == -1.0


def test_factorial_named_columns() -> None:
    expected = {
        "excess_total": 8.0,
        "excess_compute": 3.0,
        "route_fwd": 5.0,
        "route_pure": 1.0,
        "interaction_nll": 4.0,
    }
    ll = np.array([[-2.0, -3.0, -5.0, -10.0]], dtype=np.float64)
    assert FACTORIAL_COLUMNS == tuple(expected)
    assert dict(zip(FACTORIAL_COLUMNS, factorial(ll)[0], strict=True)) == expected


def test_factorial_total_equals_compute_plus_pure_plus_interaction() -> None:
    ll = -np.random.default_rng(5).uniform(0.5, 4.0, size=(50, 4))
    out = factorial(ll)
    assert out.shape == (50, 5)
    assert np.abs(out[:, 0] - (out[:, 1] + out[:, 3] + out[:, 4])).max() < 1e-12
    assert np.abs(out[:, 2] - (out[:, 3] + out[:, 4])).max() < 1e-12


def test_telescope_orientation_and_residual_sign() -> None:
    np.testing.assert_array_equal(telescope(np.array([[1.0, 3.0, 6.0, 10.0]])), [[2.0, 3.0, 4.0, 0.0]])
    row = [0.1, 0.7, 0.2, 0.9, 0.3]
    diffs = np.diff(np.asarray(row, dtype=np.float64))
    total = np.add.accumulate(diffs)[-1]
    out = telescope(np.array([row], dtype=np.float64))
    np.testing.assert_array_equal(out[0, :4], diffs)
    assert out[0, 4] == total - (row[-1] - row[0])


def test_telescope_closure_and_failure() -> None:
    chain = np.array([[-1.0, -1.5, -1.25, -2.0]], dtype=np.float64)
    np.testing.assert_array_equal(telescope(chain), [[-0.5, 0.25, -0.75, 0.0]])
    rng = np.random.default_rng(9)
    five = -rng.uniform(0.5, 4.0, size=(30, 5))
    out = telescope(five)
    assert out.shape == (30, 5)
    assert np.abs(out[:, -1]).max() < 1e-12
    with pytest.raises(ValueError):
        telescope(np.array([[0.0, 1e16, 1.0, 0.0]], dtype=np.float64))
    with pytest.raises(ValueError):
        telescope(np.array([[0.0, math.nan, 1.0, 0.0]], dtype=np.float64))
    with pytest.raises(ValueError):
        telescope(np.zeros((1, 3), dtype=np.float64))
