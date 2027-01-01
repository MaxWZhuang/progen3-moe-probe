import random

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.confounds import (
    Estimate,
    binary_auc,
    corrections,
    margin_features,
    pool_slots,
    rho_difference,
    rho_differences,
    suffix_fit,
    summarize,
)
from progen3_moe.types import Draws, FloatArray, IntArray


def _draws(rows: list[list[int]]) -> Draws:
    return np.array(rows, dtype=np.uint16)


def _midrank(v: FloatArray) -> FloatArray:
    return np.array([(v < a).sum() + ((v == a).sum() + 1) / 2 for a in v])


def _pearson(a: FloatArray, b: FloatArray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def _pairwise_auc(score: FloatArray, positive: NDArray[np.bool_], take: IntArray) -> float:
    p = score[take][positive[take]]
    q = score[take][~positive[take]]
    wins = (p[:, None] > q[None]).sum() + 0.5 * (p[:, None] == q[None]).sum()
    return float(wins / (p.size * q.size))


def test_summarize_quantiles_and_counts() -> None:
    out = summarize(2.5, np.array([1.0, 2.0, 3.0, 4.0, np.nan]))
    assert out.estimate == 2.5
    assert out.lo == pytest.approx(1.075, abs=1e-12)
    assert out.hi == pytest.approx(3.925, abs=1e-12)
    assert (out.valid, out.undefined) == (4, 1)


def test_summarize_all_degenerate() -> None:
    out = summarize(0.3, np.array([np.nan, np.inf]))
    assert out.estimate == 0.3
    assert np.isnan(out.lo) and np.isnan(out.hi)
    assert (out.valid, out.undefined) == (0, 2)


def test_estimate_rejects_finite_bounds_without_replicates() -> None:
    with pytest.raises(ValueError):
        Estimate(0.0, 0.0, 1.0, 0, 3)


def test_suffix_fit_hand_slope() -> None:
    x = np.array([0.0, 100.0, 200.0, 300.0])
    delta = 1.0 + 2.0 * x / 100
    site = np.arange(4, dtype=np.int64)
    out = suffix_fit(x, delta, site, _draws([[0, 1, 2, 3], [3, 2, 1, 0]]))
    assert out.intercept == pytest.approx(1.0, abs=1e-12)
    assert out.per_100_residues.estimate == pytest.approx(2.0, abs=1e-12)
    assert out.per_100_residues.lo == pytest.approx(2.0, abs=1e-12)
    assert out.per_100_residues.hi == pytest.approx(2.0, abs=1e-12)
    assert out.r2 == pytest.approx(1.0, abs=1e-12)
    assert out.baseline_coef is None


def test_suffix_fit_baseline_coefficient() -> None:
    x = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
    z = np.array([1.0, -1.0, 2.0, 0.5, -2.0, 1.5])
    delta = 1.0 + 2.0 * x / 100 + 0.5 * z
    site = np.arange(6, dtype=np.int64)
    out = suffix_fit(x, delta, site, _draws([[0, 1, 2, 3, 4, 5]]), z)
    assert out.baseline_coef == pytest.approx(0.5, abs=1e-12)
    assert out.per_100_residues.estimate == pytest.approx(2.0, abs=1e-12)


def test_suffix_fit_bootstrap_matches_replicated_rows() -> None:
    x = np.array([0.0, 40.0, 100.0, 150.0, 210.0, 260.0, 330.0, 390.0])
    delta = np.array([0.3, 0.1, 1.2, 0.8, 2.5, 1.7, 3.9, 2.2])
    labels = np.array([10, 10, 20, 20, 30, 30, 40, 40], dtype=np.int64)
    rows = [[0, 1, 2, 3], [0, 0, 1, 3], [1, 2, 2, 3], [0, 1, 3, 3]]
    expected = np.empty(len(rows))
    for r, row in enumerate(rows):
        take = np.concatenate([np.flatnonzero(labels == 10 * (s + 1)) for s in row])
        design = np.column_stack([np.ones(take.size), x[take] / 100])
        expected[r] = np.linalg.lstsq(design, delta[take], rcond=None)[0][1]
    point = np.linalg.lstsq(np.column_stack([np.ones(8), x / 100]), delta, rcond=None)[0][1]
    out = suffix_fit(x, delta, labels, _draws(rows))
    ref = summarize(float(point), expected)
    assert out.per_100_residues.estimate == pytest.approx(ref.estimate, abs=1e-12)
    assert out.per_100_residues.lo == pytest.approx(ref.lo, abs=1e-12)
    assert out.per_100_residues.hi == pytest.approx(ref.hi, abs=1e-12)


def test_suffix_fit_constant_response_has_undefined_r2() -> None:
    x = np.array([0.0, 100.0, 200.0])
    out = suffix_fit(x, np.ones(3), np.arange(3, dtype=np.int64), _draws([[0, 1, 2]]))
    assert np.isnan(out.r2)
    assert out.per_100_residues.estimate == pytest.approx(0.0, abs=1e-12)


def test_suffix_fit_rejections() -> None:
    x = np.arange(4.0)
    site = np.arange(4, dtype=np.int64)
    with pytest.raises(ValueError):
        suffix_fit(x, np.arange(3.0), site, _draws([[0, 1, 2, 3]]))
    with pytest.raises(ValueError):
        suffix_fit(x, x, site, _draws([[0, 1, 2]]))
    with pytest.raises(ValueError):
        suffix_fit(x, np.array([0.0, np.nan, 1.0, 2.0]), site, _draws([[0, 1, 2, 3]]))


@pytest.mark.parametrize(("n", "value"), [(3, 0.1), (38, 0.9)])
@pytest.mark.parametrize("adjusted", [False, True])
def test_suffix_fit_constant_decimal_response(n: int, value: float, adjusted: bool) -> None:
    x = np.array([0.0, 100.0, 200.0]) if n == 3 else 188.0 - np.arange(n, dtype=np.float64)
    site = np.arange(n, dtype=np.int64)
    baseline = x**2 if adjusted else None
    out = suffix_fit(x, np.full(n, value), site, _draws([list(range(n))]), baseline)
    assert np.isnan(out.r2)
    assert out.per_100_residues.estimate == pytest.approx(0.0, abs=1e-12)


def test_suffix_fit_distinguishes_one_ulp_response() -> None:
    x = np.array([0.0, 100.0, 200.0])
    y = np.full(3, 0.1)
    y[-1] = np.nextafter(0.1, np.inf)
    out = suffix_fit(x, y, np.arange(3, dtype=np.int64), _draws([[0, 1, 2]]))
    assert np.isfinite(out.r2)


def test_binary_auc_exact_with_ties() -> None:
    score = np.array([1.0, 2.0, 2.0, 3.0])
    positive = np.array([False, True, False, True])
    site = np.arange(4, dtype=np.int64)
    rows = [[0, 1, 2, 3], [1, 1, 0, 2], [0, 0, 2, 2], [1, 1, 3, 3]]
    out = binary_auc(score, positive, site, _draws(rows))
    assert out.estimate == 0.875
    assert (out.valid, out.undefined) == (2, 2)
    assert out.lo == pytest.approx(0.753125, abs=1e-12)
    assert out.hi == pytest.approx(0.871875, abs=1e-12)


def test_binary_auc_single_class_point_is_undefined() -> None:
    out = binary_auc(
        np.array([1.0, 2.0]), np.array([True, True]), np.arange(2, dtype=np.int64), _draws([[0, 1]])
    )
    assert np.isnan(out.estimate)
    assert (out.valid, out.undefined) == (0, 1)


def test_binary_auc_matches_pairwise_oracle_on_clustered_draws() -> None:
    score = np.array([0.5, 0.5, 1.0, 2.0, 2.0, 3.0])
    positive = np.array([True, False, False, True, False, True])
    site = np.array([7, 7, 8, 8, 9, 9], dtype=np.int64)
    rows = [[0, 1, 2], [0, 0, 2], [1, 2, 2]]
    out = binary_auc(score, positive, site, _draws(rows))
    expected = np.array(
        [
            _pairwise_auc(score, positive, np.concatenate([np.flatnonzero(site == 7 + s) for s in row]))
            for row in rows
        ]
    )
    point = _pairwise_auc(score, positive, np.arange(6))
    assert out.estimate == pytest.approx(point, abs=1e-12)
    ref = summarize(point, expected)
    assert out.lo == pytest.approx(ref.lo, abs=1e-12)
    assert out.hi == pytest.approx(ref.hi, abs=1e-12)
    assert out.valid == 3


def test_rho_difference_hand_value_and_replicates() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    base = y.copy()
    other = np.array([1.0, 3.0, 2.0, 4.0])
    site = np.arange(4, dtype=np.int64)
    out = rho_difference(y, base, other, site, _draws([[0, 1, 2, 3], [0, 0, 1, 3]]))
    assert out.estimate == pytest.approx(-0.2, abs=1e-12)
    take = np.array([0, 0, 1, 3])
    brute = _pearson(_midrank(y[take]), _midrank(other[take])) - _pearson(
        _midrank(y[take]), _midrank(base[take])
    )
    ref = summarize(-0.2, np.array([-0.2, brute]))
    assert out.lo == pytest.approx(ref.lo, abs=1e-12)
    assert out.hi == pytest.approx(ref.hi, abs=1e-12)
    assert out.valid == 2


def test_rho_difference_constant_resample_is_undefined() -> None:
    y = np.array([1.0, 2.0, 3.0])
    out = rho_difference(y, y, y[::-1].copy(), np.arange(3, dtype=np.int64), _draws([[0, 0, 0], [0, 1, 2]]))
    assert (out.valid, out.undefined) == (1, 1)


def test_paired_rank_differences_share_sites() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    others = (-y, np.array([1.0, 1.0, 2.0, 3.0]), y.copy())
    for v in (y, *others):
        v.flags.writeable = False
    site = np.array([1, 2, 3, 4], dtype=np.int64)
    draws = _draws([[0, 0, 1, 1], [2, 2, 3, 3], [1, 1, 1, 1]])
    out = rho_differences(y, y.copy(), others, site, draws)
    tied = float(4.5 / np.sqrt(22.5)) - 1.0
    want = [(-2.0, -2.0, -2.0, 2, 1), (tied, 0.0, 0.0, 1, 2), (0.0, 0.0, 0.0, 2, 1)]
    assert [(e.estimate, e.lo, e.hi, e.valid, e.undefined) for e in out] == want


def test_paired_rank_differences_validate_all_columns() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    site = np.array([1, 2, 3, 4], dtype=np.int64)
    draws = _draws([[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="nonempty"):
        rho_differences(y, y, (), site, draws)
    later = np.array([1.0, np.nan, 3.0, 4.0])
    with pytest.raises(ValueError, match="finite"):
        rho_differences(y, y, (y[::-1].copy(), later), site, draws)


def _sites(n_sites: int) -> IntArray:
    return np.repeat(np.arange(n_sites, dtype=np.int64), 2)


def test_corrections_closed_forms() -> None:
    site = _sites(10)
    x = np.arange(20, dtype=np.float64) * 10
    t = x / 100
    base = np.sin(np.arange(20.0))
    delta = 0.5 * t**3 - t**2 + 2 * t + 1
    other = base + delta
    r4 = np.cos(np.arange(20.0))
    out = corrections(x, site, base, other, r4, 1.5)
    assert list(out) == ["raw", "linear", "cubic_oof", "site_R4", "site_total", "loo_R4", "loo_total"]
    np.testing.assert_array_equal(out["raw"], other)
    np.testing.assert_allclose(out["linear"], other - 1.5 * x / 100, atol=1e-12)
    np.testing.assert_allclose(out["cubic_oof"], base, atol=1e-9)
    pair_mean = r4.reshape(10, 2).mean(1).repeat(2)
    np.testing.assert_allclose(out["site_R4"], other - pair_mean, atol=1e-12)
    np.testing.assert_allclose(out["loo_R4"], other - r4.reshape(10, 2)[:, ::-1].ravel(), atol=1e-12)
    np.testing.assert_allclose(out["loo_total"], other - delta.reshape(10, 2)[:, ::-1].ravel(), atol=1e-12)
    np.testing.assert_allclose(out["site_total"], other - delta.reshape(10, 2).mean(1).repeat(2), atol=1e-12)


def test_corrections_does_not_mutate_inputs() -> None:
    x = np.arange(20, dtype=np.float64)
    other = np.linspace(0, 1, 20)
    before = other.copy()
    out = corrections(x, _sites(10), np.zeros(20), other, np.ones(20), 0.0)
    out["raw"][0] = 99.0
    np.testing.assert_array_equal(other, before)


@pytest.mark.parametrize("key", ["site_R4", "site_total", "loo_R4", "loo_total"])
def test_corrections_constant_nondyadic_deltas_center_to_exact_zero(key: str) -> None:
    n = 100
    site = np.tile(np.arange(10, dtype=np.int64), 10)
    length = ((np.arange(n) * 37) % n).astype(np.float64) * 10
    out = corrections(length, site, np.zeros(n), np.full(n, 0.9), np.full(n, 0.9), 1.5)
    np.testing.assert_array_equal(out[key], np.zeros(n))


def test_corrections_rejects_singleton_and_shape_mismatch() -> None:
    x = np.arange(6, dtype=np.float64)
    z = np.zeros(6)
    with pytest.raises(ValueError):
        corrections(x, np.array([0, 0, 1, 1, 2, 3], dtype=np.int64), z, z, z, 0.0)
    with pytest.raises(ValueError):
        corrections(x, _sites(3), z, z[:5], z, 0.0)
    with pytest.raises(ValueError):
        corrections(x, _sites(3), z, z, z, float("nan"))


def test_pool_slots_windows_and_order() -> None:
    values = np.arange(2 * 2 * 3 * 192, dtype=np.float64).reshape(2, 2, 3, 192)
    slots = np.array([[100, 91], [1, 190]], dtype=np.int64)
    out = pool_slots(values, slots)
    assert out.shape == (2, 3 * 191)
    for i in range(2):
        expected = np.concatenate([values[i, d, :, slots[i, d] : 191].ravel() for d in range(2)])
        np.testing.assert_array_equal(out[i], expected)
    assert not np.isin(values[:, :, :, 191], out).any()


def test_pool_slots_preserves_float_dtype() -> None:
    slots = np.array([[100, 91]], dtype=np.int64)
    for dtype in (np.float32, np.float64):
        assert pool_slots(np.zeros((1, 2, 1, 192), dtype=dtype), slots).dtype == dtype


def _margin_inputs() -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    rng = np.random.default_rng(0)
    logit = rng.normal(size=(4, 40)).astype(np.float32)
    logit[:, 0] = np.float32(0.1)
    logit[:, 1] = np.float32(0.2)
    logit[1, 5:9] = np.float32(0)
    second = rng.uniform(size=(4, 40)).astype(np.float32)
    return logit, second, np.array([True, True, False, True])


def test_margin_features_quantiles_before_promotion() -> None:
    logit = np.zeros((1, 7), dtype=np.float32)
    logit[0, :2] = (np.float32(0.1), np.float32(0.2))
    logit[0, 2:] = np.float32(1)
    second = np.ones((1, 7), dtype=np.float32)
    _, feats = margin_features(logit, second, np.array([True]))
    native = float(np.quantile(logit, 0.05, axis=1)[0])
    early = float(np.quantile(logit.astype(np.float64), 0.05, axis=1)[0])
    assert native != early
    assert feats["neg_p05"][0] == -native
    assert feats["neg_p05"][0] != -early
    assert abs(native - 0.13) < 1e-6
    assert set(feats) == {"neg_min", "max_w2", "count_le", "frac_le", "zero_count", "neg_p01", "neg_p05"}
    assert all(v.dtype == np.float64 for v in feats.values())


def test_margin_features_closed_forms_and_ties() -> None:
    logit, second, cal = _margin_inputs()
    tau, feats = margin_features(logit, second, cal)
    assert tau == float(np.quantile(logit[cal], 0.01))
    np.testing.assert_array_equal(feats["neg_min"], -logit.min(1).astype(np.float64))
    np.testing.assert_array_equal(feats["max_w2"], second.max(1).astype(np.float64))
    np.testing.assert_array_equal(feats["zero_count"], [0, 4, 0, 0])
    np.testing.assert_array_equal(feats["neg_p01"], -np.quantile(logit, 0.01, axis=1).astype(np.float64))
    expected = np.array([sum(float(v) <= tau for v in row) for row in logit], dtype=np.float64)
    np.testing.assert_array_equal(feats["count_le"], expected)
    np.testing.assert_array_equal(feats["frac_le"], expected / 40)


def test_margin_features_tau_tie_counts_equal_values() -> None:
    logit = np.full((2, 3), 2, dtype=np.float32)
    tau, feats = margin_features(logit, np.zeros((2, 3), dtype=np.float32), np.array([True, False]))
    assert tau == 2.0
    np.testing.assert_array_equal(feats["count_le"], [3.0, 3.0])
    np.testing.assert_array_equal(feats["frac_le"], [1.0, 1.0])


def test_margin_features_rejections() -> None:
    logit, second, cal = _margin_inputs()
    with pytest.raises(ValueError):
        margin_features(logit.astype(np.float64), second, cal)
    with pytest.raises(ValueError):
        margin_features(logit, second.astype(np.float64), cal)
    with pytest.raises(ValueError):
        margin_features(logit, second[:3], cal)
    with pytest.raises(ValueError):
        margin_features(logit, second, cal[:3])
    with pytest.raises(ValueError):
        margin_features(logit, second, np.zeros(4, dtype=np.bool_))
    with pytest.raises(ValueError):
        margin_features(logit, second, cal.astype(np.int64))
    with pytest.raises(ValueError):
        margin_features(logit[:0], second[:0], cal[:0])
    with pytest.raises(ValueError):
        margin_features(logit, -second, cal)
    bad = logit.copy()
    bad[0, 0] = np.float32(np.nan)
    with pytest.raises(ValueError):
        margin_features(bad, second, cal)


def test_pool_slots_rejections() -> None:
    values = np.zeros((1, 2, 1, 192))
    with pytest.raises(ValueError):
        pool_slots(values, np.array([[100, 90]], dtype=np.int64))
    with pytest.raises(ValueError):
        pool_slots(values, np.array([[0, 191]], dtype=np.int64))
    with pytest.raises(ValueError):
        pool_slots(values, np.array([[191, 0]], dtype=np.int64))
    with pytest.raises(ValueError):
        pool_slots(values, np.array([[100, 91], [100, 91]], dtype=np.int64))
    with pytest.raises(ValueError):
        pool_slots(np.zeros((1, 3, 1, 192)), np.array([[100, 91]], dtype=np.int64))
    with pytest.raises(ValueError):
        pool_slots(np.zeros((1, 2, 1, 191)), np.array([[100, 91]], dtype=np.int64))


@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_suffix_identifiable_draws(offset: float) -> None:
    length = np.array([100.0, 200.0]) + offset
    site = np.array([1, 2], dtype=np.int64)
    out = suffix_fit(length, np.array([10.0, 12.0]), site, _draws([[0, 0], [0, 1], [1, 1]]))
    est = out.per_100_residues
    assert (est.valid, est.undefined) == (1, 2)
    assert est.lo == est.hi
    assert est.lo == pytest.approx(2.0, rel=0, abs=1e-12)
    assert est.estimate == pytest.approx(2.0, rel=0, abs=1e-12)


def test_suffix_no_identifiable_draws() -> None:
    site = np.array([1, 2], dtype=np.int64)
    out = suffix_fit(np.array([100.0, 200.0]), np.array([10.0, 12.0]), site, _draws([[0, 0], [1, 1]]))
    est = out.per_100_residues
    assert (est.valid, est.undefined) == (0, 2)
    assert np.isnan(est.lo)
    assert np.isnan(est.hi)
    assert est.estimate == pytest.approx(2.0, rel=0, abs=1e-12)


def test_adjusted_slope_identification() -> None:
    length = np.array([0.0, 100.0, 200.0, 300.0])
    z = np.array([0.0, 1.0, 2.0, 2.0])
    delta = 3.0 + 2.0 * length / 100 + 0.5 * z
    site = np.arange(4, dtype=np.int64)
    rows = [[0, 1, 2, 3], [0, 1, 2, 2], [2, 3, 2, 3], [3, 3, 3, 3]]
    est = suffix_fit(length, delta, site, _draws(rows), z).per_100_residues
    assert (est.valid, est.undefined) == (2, 2)
    for value in (est.estimate, est.lo, est.hi):
        assert value == pytest.approx(2.0, rel=0, abs=1e-12)
    constant_z = suffix_fit(length, delta, site, _draws([rows[2]]), z).per_100_residues
    assert (constant_z.valid, constant_z.undefined) == (1, 0)
    assert constant_z.lo == constant_z.hi
    assert constant_z.lo == pytest.approx(2.0, rel=0, abs=1e-12)
    confounded = suffix_fit(length, delta, site, _draws([rows[1]]), z).per_100_residues
    assert (confounded.valid, confounded.undefined) == (0, 1)
    assert np.isnan(confounded.lo)
    assert np.isnan(confounded.hi)


def test_single_cluster_with_internal_variation() -> None:
    length = np.array([0.0, 100.0, 200.0, 300.0])
    delta = 1.0 + 2.0 * length / 100
    site = np.array([0, 0, 1, 1], dtype=np.int64)
    est = suffix_fit(length, delta, site, _draws([[0, 0], [1, 1], [0, 1]])).per_100_residues
    assert (est.valid, est.undefined) == (3, 0)
    for value in (est.estimate, est.lo, est.hi):
        assert value == pytest.approx(2.0, rel=0, abs=1e-12)


def test_singular_point_rejected() -> None:
    site = np.arange(3, dtype=np.int64)
    delta = np.array([1.0, 2.0, 4.0])
    draws = _draws([[0, 1, 2]])
    ramp = np.array([0.0, 100.0, 200.0])
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(np.full(3, 100.0), delta, site, draws)
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(ramp, delta, site, draws, ramp / 100)
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(ramp, delta, site, draws, np.ones(3))


def test_suffix_response_translation() -> None:
    length = np.array([100.0, 200.0])
    site = np.array([1, 2], dtype=np.int64)
    outcome = np.array([10.0, 12.0]) + 100.0
    est = suffix_fit(length, outcome, site, _draws([[0, 0], [0, 1], [1, 1]])).per_100_residues
    assert (est.valid, est.undefined) == (1, 2)
    assert est.lo == est.hi
    assert est.lo == pytest.approx(2.0, rel=0, abs=1e-12)
    assert est.estimate == pytest.approx(2.0, rel=0, abs=1e-12)


def test_repeated_decimal_site() -> None:
    length = np.repeat([84.0, 185.0], 100)
    site = np.repeat(np.array([0, 1], dtype=np.int64), 100)
    outcome = 3.0 + length / 100
    est = suffix_fit(length, outcome, site, _draws([[0, 0], [0, 1]])).per_100_residues
    assert (est.valid, est.undefined) == (1, 1)
    assert est.lo == est.hi
    assert est.lo == pytest.approx(1.0, rel=0, abs=1e-12)
    assert est.estimate == pytest.approx(1.0, rel=0, abs=1e-12)


def test_translated_ulp_slope() -> None:
    """Slope of a one-ulp step over x = 0, 100, 200 is half an ulp per 100 and R^2 = 3/4."""
    x = np.array([0.0, 100.0, 200.0])
    y = np.array([0.1, 0.1, np.nextafter(0.1, np.inf)])
    site = np.arange(3, dtype=np.int64)
    for response in (y, y - 0.1):
        out = suffix_fit(x, response, site, _draws([[0, 1, 2]]))
        assert out.r2 == pytest.approx(0.75, rel=0, abs=1e-12)
        est = out.per_100_residues
        for value in (est.estimate, est.lo, est.hi):
            assert value / np.spacing(0.1) == pytest.approx(0.5, rel=0, abs=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1 / 16384])
def test_adjusted_rescaling_preserves_identified_draws(scale: float) -> None:
    """Exactly linear response with a quadratic nuisance: draws of three distinct sites are identified."""
    site = np.repeat(np.array([2, 3, 4], dtype=np.int64), [10, 11, 17])
    length = np.asarray(188.0 - site, dtype=np.float64)
    nuisance = scale * length**2
    rng = random.Random(20260414)
    triples = [[rng.randrange(3) for _ in range(3)] for _ in range(1000)]
    assert sum(len(set(t)) == 3 for t in triples) == 218
    identity = suffix_fit(length, length / 100, site, _draws([[0, 1, 2]]), nuisance).per_100_residues
    assert (identity.valid, identity.undefined) == (1, 0)
    full = suffix_fit(length, length / 100, site, _draws(triples), nuisance)
    assert (full.per_100_residues.valid, full.per_100_residues.undefined) == (218, 782)
    assert full.r2 == pytest.approx(1.0, rel=0, abs=1e-12)
    for est in (identity, full.per_100_residues):
        for value in (est.estimate, est.lo, est.hi):
            assert value == pytest.approx(1.0, rel=0, abs=1e-12)


def test_slope_is_invariant_to_quadratic_units() -> None:
    """Rescaling the quadratic nuisance by an exact power of two leaves the length slope unchanged."""
    site = np.arange(18, dtype=np.int64)
    length = np.arange(18, dtype=np.float64) * 10.0
    z = ((length - length.mean()) / 100) ** 2
    y = length / 100 + z
    rng = random.Random(20260414)
    draws = _draws([[rng.randrange(18) for _ in range(18)] for _ in range(200)])
    base = suffix_fit(length, y, site, draws, z)
    scaled = suffix_fit(length, y, site, draws, 2048 * z)
    for out in (base, scaled):
        est = out.per_100_residues
        assert est.valid == 200
        for value in (est.estimate, est.lo, est.hi):
            assert value == pytest.approx(1.0, rel=0, abs=1e-12)
    assert base.per_100_residues == scaled.per_100_residues


def test_affine_adjacent_lengths() -> None:
    """Slope on adjacent lengths with nuisance z is identified iff sites {2, 3} or {0, 1, 3} are drawn."""
    length = np.arange(111.0, 115.0)
    y = np.array([0.0, 1.0, 0.0, 1.0])
    z = np.array([0.0, 1.0, 2.0, 2.0])
    site = np.arange(4, dtype=np.int64)
    rng = random.Random(20260414)
    rows = [[rng.randrange(4) for _ in range(4)] for _ in range(1000)]
    valid = sum({2, 3} <= set(r) or {0, 1, 3} <= set(r) for r in rows)
    assert valid == 581
    draws = _draws(rows)
    default = suffix_fit(length, y, site, draws, z).per_100_residues
    assert (default.valid, default.undefined) == (581, 419)
    assert default.estimate == pytest.approx(200 / 3, rel=0, abs=1e-12)
    assert default.lo == pytest.approx(-100.0, rel=0, abs=1e-12)
    assert default.hi == pytest.approx(100.0, rel=0, abs=1e-12)
    moments = suffix_fit(length, y, site, draws, z, solver="moments").per_100_residues
    assert (moments.valid, moments.undefined) == (581, 419)


def test_affine_point_rejected() -> None:
    """Length, intercept and nuisance z = length - 111 are collinear, so the point fit has rank 2."""
    baseline = np.arange(3.0)
    length = 111.0 + baseline
    y = np.array([0.0, 1.0, 0.0])
    site = np.arange(3, dtype=np.int64)
    draws = _draws([[0, 1, 2]])
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(length, y, site, draws, baseline)
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(length, y, site, draws, baseline, solver="moments")


def test_tied_adjusted_scores() -> None:
    """Two-valued corrections are rank-equivalent to the reference, so the rho difference is exactly zero."""
    site = np.repeat(np.array([2, 3], dtype=np.int64), 12)
    reference = np.tile([0.0] * 8 + [1.0] * 4, 2)
    other = 2.0 * reference + (site - 2.0)
    y = np.arange(24.0)
    out = corrections(
        np.asarray(188.0 - site, dtype=np.float64), site, reference, other, other - reference, 0.0
    )
    total = np.where(reference == 0, -1 / 3, 5 / 3)
    leave_one_out = np.where(reference == 0, -4 / 11, 19 / 11)
    for key in ("site_total", "site_R4", "loo_total", "loo_R4"):
        corrected = out[key]
        expected = total if key.startswith("site_") else leave_one_out
        np.testing.assert_array_equal(corrected, expected)
        est = rho_difference(y, reference, corrected, site, _draws([[0, 0], [0, 1], [1, 0], [1, 1]]))
        assert est.valid == 4
        assert est.undefined == 0
        assert (est.estimate, est.lo, est.hi) == (0.0, 0.0, 0.0)


def test_slope_support_ignores_absent_observations() -> None:
    """Draw support is identified by drawn sites only: site 3 must be present with two other distinct sites."""
    site = np.arange(4, dtype=np.int64)
    length = np.arange(100.0, 104.0)
    y = np.array([0.0, 1.0, 0.0, 1.0])
    h = float(np.spacing(1.0))
    rng = random.Random(20260414)
    rows = [[rng.randrange(4) for _ in range(4)] for _ in range(1000)]
    assert sum(3 in set(r) and len(set(r)) >= 3 for r in rows) == 523
    draws = _draws(rows)
    exact = _draws([[0, 1, 2, 2]])
    for last in (2.0, 1.0 + 4 * h):
        z = np.array([1.0, 1.0 + h, 1.0 + 2 * h, last])
        for est in (
            suffix_fit(length, y, site, exact, z).per_100_residues,
            suffix_fit(length, y, site, exact, z, solver="moments").per_100_residues,
        ):
            assert (est.valid, est.undefined) == (0, 1)
            assert np.isnan([est.lo, est.hi]).all()
        for est in (
            suffix_fit(length, y, site, draws, z).per_100_residues,
            suffix_fit(length, y, site, draws, z, solver="moments").per_100_residues,
        ):
            assert (est.valid, est.undefined) == (523, 477)
    nuisance = np.array([0.0, 0.0, 0.0, 1.0])
    for est in (
        suffix_fit(length, y, site, exact, nuisance).per_100_residues,
        suffix_fit(length, y, site, exact, nuisance, solver="moments").per_100_residues,
    ):
        assert (est.valid, est.undefined) == (1, 0)
        assert est.lo == pytest.approx(-100 / 11, rel=0, abs=1e-12)
        assert est.hi == pytest.approx(-100 / 11, rel=0, abs=1e-12)


def test_duplicate_per_hundred_column() -> None:
    """A nuisance column proportional to length duplicates a design column, so the fit has deficient rank."""
    length = np.arange(111.0, 114.0)
    y = np.array([0.0, 1.0, 0.0])
    site = np.arange(3, dtype=np.int64)
    draws = _draws([[0, 1, 2]])
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(length, y, site, draws, length / 100)
    with pytest.raises(ValueError, match="rank"):
        suffix_fit(length, y, site, draws, length / 100, solver="moments")


def test_tiny_draw_response() -> None:
    """Responses differing by one ulp give slope 6h/11 per residue, 600h/11 per hundred, in either row order."""
    h = float(np.spacing(1.0))
    length = np.arange(100.0, 104.0)
    y = np.array([1.0, 1.0, 1.0 + h, 2.0])
    site = np.arange(4, dtype=np.int64)
    draws = _draws([[0, 1, 2, 2]])
    for rows in (slice(None), slice(None, None, -1)):
        est = suffix_fit(length[rows], y[rows], site[rows], draws).per_100_residues
        assert (est.valid, est.undefined) == (1, 0)
        assert est.lo / h == pytest.approx(600 / 11, rel=0, abs=1e-12)
        assert est.hi / h == pytest.approx(600 / 11, rel=0, abs=1e-12)
