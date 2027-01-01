import math
import random
from typing import cast

import numpy as np
import pytest

from progen3_moe.analysis.baselines import Baseline, PanelScore, evaluate, pooled
from progen3_moe.types import FloatArray, IntArray, Interval


def _ranks(v: list[float]) -> list[float]:
    return [sum(u < a for u in v) + 0.5 * (sum(u == a for u in v) + 1) for a in v]


def _rho(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return math.nan
    a, b = _ranks(x), _ranks(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    saa = sum((u - ma) ** 2 for u in a)
    sbb = sum((u - mb) ** 2 for u in b)
    if saa == 0.0 or sbb == 0.0:
        return math.nan
    return sum((u - ma) * (v - mb) for u, v in zip(a, b, strict=True)) / math.sqrt(saa * sbb)


def _w(x: list[float], y: list[float]) -> tuple[float, int]:
    credit, pairs = 0.0, 0
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if y[i] == y[j]:
                continue
            pairs += 1
            if x[i] == x[j]:
                credit += 0.5
            elif (x[i] - x[j]) * (y[i] - y[j]) > 0:
                credit += 1.0
    return (credit / pairs if pairs else math.nan), pairs


def _mean_defined(v: list[float]) -> float:
    ok = [u for u in v if not math.isnan(u)]
    return sum(ok) / len(ok) if ok else math.nan


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or bool(a == pytest.approx(b, abs=1e-12))


def _check_interval(iv: Interval, estimate: float, draws: list[float], n_units: int) -> None:
    valid = np.array([d for d in draws if not math.isnan(d)])
    assert _same(iv.estimate, estimate)
    assert iv.n_units == n_units
    assert iv.n_boot == len(draws)
    assert iv.n_valid_draws == valid.size
    assert iv.n_degenerate_draws == len(draws) - valid.size
    assert iv.se == pytest.approx(float(np.std(valid, ddof=1)), abs=1e-12)
    assert iv.ci_low == pytest.approx(float(np.quantile(valid, 0.025)), abs=1e-12)
    assert iv.ci_high == pytest.approx(float(np.quantile(valid, 0.975)), abs=1e-12)


SITE = np.array([3, 1, 3, 7, 1, 3, 1, 7, 9, 9, 3, 7], dtype=np.int64)
OUTCOME = np.array([3.0, 5.0, 1.0, 2.0, 1.0, 2.0, 3.0, 1.0, 4.0, 5.0, 1.5, 3.0])
SCORE = np.array([1.0, 3.0, 2.0, 0.5, 2.0, 3.0, 1.0, 0.5, 1.0, 2.0, 0.0, 0.5])


def _rows(site: IntArray, k: int) -> list[list[int]]:
    return [np.flatnonzero(site == s).tolist() for s in sorted(set(site.tolist())) if (site == s).sum() >= k]


def test_known_point_values() -> None:
    site = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    outcome = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    score = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])
    res = evaluate(site, outcome, score, min_size=3, n_boot=50)
    assert isinstance(res, Baseline)
    assert (res.n_variants, res.n_sites, res.k_eligible) == (6, 2, 2)
    assert (res.k_w_defined, res.k_rho_defined, res.comparable_pairs) == (2, 2, 6)
    assert res.w.estimate == 0.5
    assert res.rho.estimate == 0.0
    assert res.global_rho.estimate == pytest.approx(_rho(score.tolist(), outcome.tolist()), abs=1e-12)
    assert res.w.n_units == res.rho.n_units == 2


def test_point_values_match_brute_force_and_bootstrap_oracle() -> None:
    n_boot, seed = 40, 11
    res = evaluate(SITE, OUTCOME, SCORE, min_size=3, n_boot=n_boot, seed=seed)
    blocks = _rows(SITE, 3)
    ws = [_w([SCORE[i] for i in b], [OUTCOME[i] for i in b]) for b in blocks]
    rhos = [_rho([SCORE[i] for i in b], [OUTCOME[i] for i in b]) for b in blocks]
    assert (res.n_sites, res.k_eligible) == (4, 3)
    assert res.k_rho_defined == 2
    assert res.comparable_pairs == sum(p for _, p in ws)
    assert res.k_w_defined == sum(not math.isnan(v) for v, _ in ws)
    assert res.k_rho_defined == sum(not math.isnan(v) for v in rhos)
    k = len(blocks)
    wv = [v for v, _ in ws]
    rng = random.Random(seed)
    picks = [[rng.randrange(k) for _ in range(k)] for _ in range(n_boot)]
    _check_interval(res.w, _mean_defined(wv), [_mean_defined([wv[i] for i in p]) for p in picks], k)
    _check_interval(res.rho, _mean_defined(rhos), [_mean_defined([rhos[i] for i in p]) for p in picks], k)
    all_sites = sorted(set(SITE.tolist()))
    rng = random.Random(seed)
    gdraws = []
    for _ in range(n_boot):
        rows = [r for _ in all_sites for r in np.flatnonzero(SITE == all_sites[rng.randrange(len(all_sites))])]
        gdraws.append(_rho([SCORE[r] for r in rows], [OUTCOME[r] for r in rows]))
    _check_interval(res.global_rho, _rho(SCORE.tolist(), OUTCOME.tolist()), gdraws, len(all_sites))


def test_row_and_site_order_do_not_matter_and_short_sites_stay_in_global() -> None:
    perm = np.random.default_rng(3).permutation(SITE.size)
    a = evaluate(SITE, OUTCOME, SCORE, min_size=3, n_boot=30, seed=5)
    b = evaluate(SITE[perm], OUTCOME[perm], SCORE[perm], min_size=3, n_boot=30, seed=5)
    assert (a.n_sites, a.k_eligible, a.comparable_pairs) == (b.n_sites, b.k_eligible, b.comparable_pairs)
    assert _same(a.w.estimate, b.w.estimate) and _same(a.rho.estimate, b.rho.estimate)
    assert _same(a.global_rho.estimate, b.global_rho.estimate)
    assert a.global_rho.n_units == 4 and a.w.n_units == 3 and b.global_rho.n_units == 4


def test_constant_site_is_undefined_not_zero() -> None:
    site = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    outcome = np.array([5.0, 5.0, 5.0, 1.0, 2.0, 3.0])
    score = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    res = evaluate(site, outcome, score, min_size=3, n_boot=60)
    assert (res.k_eligible, res.k_w_defined, res.k_rho_defined, res.comparable_pairs) == (2, 1, 1, 3)
    assert res.w.estimate == 1.0 and res.rho.estimate == 1.0
    assert res.w.n_degenerate_draws > 0
    assert res.w.n_valid_draws + res.w.n_degenerate_draws == 60


def test_tied_model_gives_half_credit_and_undefined_rho() -> None:
    site = np.zeros(4, dtype=np.int64)
    res = evaluate(site, np.array([1.0, 2.0, 3.0, 3.0]), np.ones(4), min_size=4, n_boot=10)
    assert res.w.estimate == 0.5 and res.comparable_pairs == 5
    assert math.isnan(res.rho.estimate) and res.k_rho_defined == 0
    assert res.rho.n_valid_draws == 0 and math.isnan(res.rho.se)
    assert math.isnan(res.global_rho.estimate)


def test_assay_ties_are_excluded_from_w() -> None:
    site = np.zeros(3, dtype=np.int64)
    res = evaluate(site, np.array([1.0, 1.0, 2.0]), np.array([0.0, 5.0, 1.0]), min_size=3, n_boot=5)
    assert res.comparable_pairs == 2 and res.w.estimate == 0.5


@pytest.mark.parametrize("bad", ["nan", "shape", "ndim", "dtype", "empty", "min_size", "no_site"])
def test_evaluate_rejects_malformed_inputs(bad: str) -> None:
    site = np.zeros(4, dtype=np.int64)
    y = np.array([1.0, 2.0, 3.0, 4.0])
    s = y.copy()
    kw = 4
    if bad == "nan":
        s = np.array([1.0, np.nan, 3.0, 4.0])
    elif bad == "shape":
        s = s[:3]
    elif bad == "ndim":
        y = y.reshape(2, 2)
    elif bad == "dtype":
        site = cast(IntArray, site.astype(np.int32))
    elif bad == "empty":
        site, y, s = site[:0], y[:0], s[:0]
    elif bad == "min_size":
        kw = 0
    else:
        kw = 5
    with pytest.raises(ValueError):
        evaluate(site, y, s, min_size=kw, n_boot=5)


def _pooled_oracle(strata: IntArray, y: FloatArray, s: FloatArray, n_boot: int, seed: int) -> None:
    res = pooled(strata, y, s, n_boot=n_boot, seed=seed)
    groups = [np.flatnonzero(strata == g).tolist() for g in sorted(set(strata.tolist()))]
    rng = random.Random(seed)
    w_d: list[float] = []
    r_d: list[float] = []
    for _ in range(n_boot):
        pick = [idx[rng.randrange(len(idx))] for idx in groups for _ in idx]
        xs, ys = [float(s[i]) for i in pick], [float(y[i]) for i in pick]
        w_d.append(_w(xs, ys)[0])
        r_d.append(_rho(xs, ys))
    w0, pairs = _w(s.tolist(), y.tolist())
    assert isinstance(res, PanelScore)
    assert res.comparable_pairs == pairs
    _check_interval(res.w, w0, w_d, strata.size)
    _check_interval(res.rho, _rho(s.tolist(), y.tolist()), r_d, strata.size)


def test_pooled_matches_resampling_oracle_with_unsorted_strata() -> None:
    strata = np.array([2, 0, 1, 0, 2, 0, 1, 2], dtype=np.int64)
    y = np.array([1.0, 3.0, 2.0, 2.0, 5.0, 1.0, 4.0, 3.0])
    s = np.array([0.5, -1.0, -2.0, -1.0, 0.0, -3.0, 1.0, 0.5])
    _pooled_oracle(strata, y, s, 60, 7)


def test_pooled_hand_worked_point() -> None:
    strata = np.array([0, 0, 1], dtype=np.int64)
    res = pooled(strata, np.array([1.0, 2.0, 3.0]), np.array([-5.0, -4.0, -9.0]), n_boot=4, seed=1)
    assert res.comparable_pairs == 3
    assert res.w.estimate == pytest.approx(1.0 / 3.0, abs=1e-15)
    assert res.rho.estimate == pytest.approx(-0.5, abs=1e-15)
    assert res.w.n_units == res.rho.n_units == 3


def test_pooled_degenerate_draws_are_counted_not_zeroed() -> None:
    strata = np.array([0, 0], dtype=np.int64)
    res = pooled(strata, np.array([1.0, 2.0]), np.array([1.0, 2.0]), n_boot=200, seed=2)
    assert res.w.n_degenerate_draws + res.w.n_valid_draws == 200
    assert 0 < res.w.n_degenerate_draws < 200
    assert res.rho.n_degenerate_draws == res.w.n_degenerate_draws


def test_pooled_without_support_is_undefined() -> None:
    res = pooled(np.zeros(3, dtype=np.int64), np.ones(3), np.array([1.0, 2.0, 3.0]), n_boot=5)
    assert res.comparable_pairs == 0
    assert math.isnan(res.w.estimate) and math.isnan(res.rho.estimate)
    assert res.w.n_valid_draws == 0 and res.rho.n_valid_draws == 0


@pytest.mark.parametrize("bad", ["nan", "shape", "dtype", "empty", "n_boot"])
def test_pooled_rejects_malformed_inputs(bad: str) -> None:
    strata = np.zeros(3, dtype=np.int64)
    y = np.array([1.0, 2.0, 3.0])
    s = y.copy()
    n_boot = 5
    if bad == "nan":
        y = np.array([1.0, math.inf, 3.0])
    elif bad == "shape":
        s = s[:2]
    elif bad == "dtype":
        strata = cast(IntArray, strata.astype(np.float64))
    elif bad == "empty":
        strata, y, s = strata[:0], y[:0], s[:0]
    else:
        n_boot = 0
    with pytest.raises(ValueError):
        pooled(strata, y, s, n_boot=n_boot)


def test_evaluate_compensated_intervals_exact() -> None:
    positions = np.repeat(np.arange(9, dtype=np.int64), 4)
    y = np.tile(np.array([0.0, 1.0, 2.0, 3.0]), 9)
    x = np.array([[1.0, 0.0, 2.0, 3.0], [3.0, 1.0, 0.0, 2.0], [3.0, 0.0, 2.0, 1.0]] * 3).ravel()
    result = evaluate(positions, y, x, min_size=4, n_boot=25, seed=17)
    assert result.rho.se == 0.19595917942265428
    assert result.rho.ci_high == 0.2666666666666667
    assert result.global_rho.se == 0.19595917942265423
