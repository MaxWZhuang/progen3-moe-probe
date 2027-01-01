import math
from collections import Counter

import numpy as np
import pytest

from progen3_moe.analysis.precision import Decomposition, decompose, shift
from progen3_moe.resampling import draw_sites, interval
from progen3_moe.types import Draws, FloatArray, IntArray

SITE_LIST = [4, 4, 4, 9, 9, 2, 7, 7, 7, 7, 11]
SITE: IntArray = np.array(SITE_LIST, dtype=np.int64)
N_SITES = len(set(SITE_LIST))
DRAWS: Draws = draw_sites(N_SITES, 64, 11)
NAMES = (
    "excess_total",
    "excess_compute",
    "route_fwd",
    "route_pure",
    "interaction_nll",
    "interaction_ll",
    "t1_protection",
    "t2_residual_drift_and_weight_gap",
    "t3_fixed_route_bf16_noise",
    "total_ll_diff",
)


def _ll(columns: int, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed)
    scale = 10.0 ** rng.integers(-9, 2, size=(len(SITE_LIST), columns))
    return np.asarray(rng.normal(size=(len(SITE_LIST), columns)) * scale, dtype=np.float64)


def _expected(ll: FloatArray, b: int, c: int) -> dict[str, list[float]]:
    a, bb, cc, d, e = (ll[:, k].tolist() for k in (0, b, c, 3, 4))
    return {
        "excess_total": [x - w for x, w in zip(a, d)],
        "excess_compute": [x - y for x, y in zip(a, cc)],
        "route_fwd": [y - w for y, w in zip(cc, d)],
        "route_pure": [x - z for x, z in zip(a, bb)],
        "interaction_nll": [(y - w) - (x - z) for x, z, y, w in zip(a, bb, cc, d)],
        "interaction_ll": [(w - y) - (z - x) for x, z, y, w in zip(a, bb, cc, d)],
        "t1_protection": [w - v for w, v in zip(d, e)],
        "t2_residual_drift_and_weight_gap": [v - y for v, y in zip(e, cc)],
        "t3_fixed_route_bf16_noise": [y - x for y, x in zip(cc, a)],
        "total_ll_diff": [w - x for w, x in zip(d, a)],
    }


def _oracle_sums(values: list[float], site: list[int], draws: Draws) -> tuple[list[float], list[int]]:
    labels = sorted(set(site))
    totals = [math.fsum(v for v, s in zip(values, site) if s == lab) for lab in labels]
    sizes = [site.count(lab) for lab in labels]
    sums: list[float] = []
    ns: list[int] = []
    for row in draws.tolist():
        counts = Counter(row)
        sums.append(math.fsum(counts[j] * totals[j] for j in range(len(labels))))
        ns.append(sum(counts[j] * sizes[j] for j in range(len(labels))))
    return sums, ns


def _oracle_interval(values: list[float], site: list[int], draws: Draws) -> object:
    sums, ns = _oracle_sums(values, site, draws)
    means = np.array([s / k for s, k in zip(sums, ns)], dtype=np.float64)
    return interval(math.fsum(values) / len(values), means, len(set(site)))


def _check_against_oracle(ll: FloatArray, donor: bool) -> Decomposition:
    result = decompose(ll, SITE, DRAWS, donor=donor)
    b, c = (7, 6) if donor else (1, 2)
    expected = _expected(ll, b, c)
    assert tuple(result.terms) == NAMES
    for name in NAMES:
        assert result.terms[name] == _oracle_interval(expected[name], SITE_LIST, DRAWS)
    forward, total = expected["route_fwd"], expected["excess_total"]
    sums_f, _ = _oracle_sums(forward, SITE_LIST, DRAWS)
    sums_t, _ = _oracle_sums(total, SITE_LIST, DRAWS)
    reps = np.array([f / t if t != 0.0 else math.nan for f, t in zip(sums_f, sums_t)])
    point = math.fsum(forward) / math.fsum(total)
    assert result.ratio == interval(point, reps, N_SITES)
    return result


@pytest.mark.parametrize("columns", [5, 8])
def test_terms_and_ratio_replay_direct_fsum(columns: int) -> None:
    _check_against_oracle(_ll(columns, 3), donor=False)


def test_length_normalized_inputs_replay_direct_fsum() -> None:
    lengths = np.array([3.0, 3.0, 3.0, 7.0, 7.0, 5.0, 11.0, 11.0, 11.0, 11.0, 13.0])
    scaled = np.asarray(_ll(8, 5) / lengths[:, None], dtype=np.float64)
    _check_against_oracle(scaled, donor=True)


def test_nonassociative_site_sums_are_exactly_rounded() -> None:
    ll = np.zeros((len(SITE_LIST), 5), dtype=np.float64)
    ll[:, 0] = [0.1, 0.2, 0.3, 1e-13, -1e-13, 0.7, 0.1, 0.2, 0.3, 1e-9, -0.4]
    result = _check_against_oracle(ll, donor=False)
    assert result.terms["excess_total"].estimate == math.fsum(ll[:, 0].tolist()) / len(SITE_LIST)


def test_signs_and_values_hand_worked() -> None:
    ll = np.tile(np.array([1.0, 2.0, 4.0, 8.0, 3.0]), (len(SITE_LIST), 1))
    result = decompose(ll, SITE, DRAWS)
    expected = (-7.0, -3.0, -4.0, -1.0, -3.0, 3.0, 5.0, -1.0, 3.0, 7.0)
    assert tuple(result.terms[name].estimate for name in NAMES) == expected
    assert result.ratio.estimate == pytest.approx(4.0 / 7.0, abs=0.0)
    assert not result.interpretable
    assert result.max_closure == 0.0


def test_donor_policy_selects_donor_columns() -> None:
    ll8 = _ll(8, 9)
    donor = decompose(ll8, SITE, DRAWS, donor=True)
    plain = decompose(ll8, SITE, DRAWS)
    assert donor.terms == decompose(ll8[:, [0, 7, 6, 3, 4]].copy(), SITE, DRAWS).terms
    assert plain.terms == decompose(ll8[:, :5].copy(), SITE, DRAWS).terms
    assert donor.terms["route_pure"] != plain.terms["route_pure"]
    with pytest.raises(ValueError):
        decompose(_ll(5, 1), SITE, DRAWS, donor=True)


def test_closure_is_bounded_and_failure_is_rejected() -> None:
    result = decompose(_ll(8, 2), SITE, DRAWS)
    assert 0.0 <= result.max_closure < 1e-12
    bad = np.zeros((len(SITE_LIST), 5), dtype=np.float64)
    bad[:, 3] = 1.0
    bad[:, 4] = 1e20
    with pytest.raises(ValueError):
        decompose(bad, SITE, DRAWS)


def _gap_case(excess: list[float]) -> Decomposition:
    site = np.arange(len(excess), dtype=np.int64)
    ll = np.zeros((len(excess), 5), dtype=np.float64)
    ll[:, 0] = excess
    return decompose(ll, site, draw_sites(len(excess), 200, 7))


def test_denominator_gate_nonpositive_mean() -> None:
    result = _gap_case([-1.0, -2.0, 0.5, -1.5])
    assert not result.interpretable
    assert result.terms["excess_total"].estimate < 0.0
    assert result.ratio.estimate == 0.0


def test_denominator_gate_zero_denominator_is_undefined() -> None:
    result = _gap_case([0.0, 0.0, 0.0])
    assert not result.interpretable
    assert math.isnan(result.ratio.estimate)
    assert result.ratio.n_valid_draws == 0
    assert result.ratio.n_degenerate_draws == result.ratio.n_boot


def test_denominator_gate_positive_mean_interval_crossing_zero() -> None:
    result = _gap_case([0.1, -5.0, 5.0, -5.0, 5.0, 0.2])
    head = result.terms["excess_total"]
    assert head.estimate > 0.0 and head.ci_low < 0.0
    assert not result.interpretable


def test_denominator_gate_positive_interval() -> None:
    result = _gap_case([1.0, 1.1, 0.9, 1.2, 1.0, 0.8])
    assert result.terms["excess_total"].ci_low > 0.0
    assert result.interpretable


def test_rejects_invalid_inputs() -> None:
    ll = _ll(5, 4)
    with pytest.raises(ValueError):
        decompose(ll[:, :4].copy(), SITE, DRAWS)
    with pytest.raises(ValueError):
        decompose(ll.astype(np.float32).astype(np.float64)[:3], SITE, DRAWS)
    with pytest.raises(ValueError):
        decompose(ll.astype(np.float32), SITE, DRAWS)
    with pytest.raises(ValueError):
        decompose(np.where(np.arange(5) == 2, np.nan, ll), SITE, DRAWS)
    with pytest.raises(ValueError):
        decompose(ll, SITE, draw_sites(N_SITES + 1, 8, 1))
    with pytest.raises(ValueError):
        decompose(ll, SITE[:-1].copy(), DRAWS)
    with pytest.raises(ValueError):
        shift(np.full(len(SITE_LIST), np.inf), SITE, DRAWS)
    with pytest.raises(ValueError):
        shift(ll[:, 0].copy(), SITE, draw_sites(2, 8, 1))


def test_interval_se_matches_exact_sample_sd() -> None:
    draws = np.array([-2.4404735081035986, -2.2752946407794217, -1.5920625211834871])
    assert interval(0.0, draws, 3).se == float.fromhex("0x1.cc96f855270acp-2")


def test_shift_counts_and_estimate_hand_worked() -> None:
    delta = np.array([1.0, -1.0, 0.0, 2.0, 0.0], dtype=np.float64)
    site = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    result = shift(delta, site, draw_sites(3, 32, 5))
    assert (result.positive, result.negative, result.zero) == (2, 1, 2)
    assert result.estimate == 2.0 / 5.0
    assert result.lo <= result.hi


def test_shift_matches_direct_weighted_means() -> None:
    ll = _ll(8, 6)
    pairs = ((4, 5), (5, 6), (6, 2))
    for first, second in pairs:
        delta = np.asarray(ll[:, first] - ll[:, second], dtype=np.float64)
        result = shift(delta, SITE, DRAWS)
        values = delta.tolist()
        sums, ns = _oracle_sums(values, SITE_LIST, DRAWS)
        means = sorted(s / k for s, k in zip(sums, ns))
        low, high = (
            means[int(h)] + (h - int(h)) * (means[min(int(h) + 1, len(means) - 1)] - means[int(h)])
            for h in (0.025 * (len(means) - 1), 0.975 * (len(means) - 1))
        )
        assert result.estimate == float(np.mean(delta))
        assert result.lo == pytest.approx(low, abs=1e-12)
        assert result.hi == pytest.approx(high, abs=1e-12)
        assert result.positive == sum(v > 0 for v in values)
        assert result.negative == sum(v < 0 for v in values)
        assert result.zero == sum(v == 0 for v in values)
