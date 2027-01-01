import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.confounds import Estimate
from progen3_moe.analysis.overlap import Association, contingency, mantel_haenszel
from progen3_moe.types import FloatArray

BIO = np.array([[1, 0, 1, 1], [0, 0, 1, 0]], dtype=np.bool_)
NUM = np.array([[1, 1, 0, 1], [0, 1, 1, 0]], dtype=np.bool_)
SITE = np.array([5, 5, 9, 9], dtype=np.int64)
DOMAIN = np.array([0, 1, 0, 1], dtype=np.int64)


def _draws(rows: list[list[int]]) -> NDArray[np.uint16]:
    return np.array(rows, dtype=np.uint16)


def test_raw_cells_pool_layers_and_domains() -> None:
    out = contingency(BIO, NUM, SITE, DOMAIN)
    expected = np.array([[[1, 2, 0, 1]], [[1, 0, 1, 2]]], dtype=np.float64)
    np.testing.assert_array_equal(out, expected)
    flipped = contingency(BIO, NUM, np.array([9, 9, 5, 5], dtype=np.int64), DOMAIN)
    np.testing.assert_array_equal(flipped, expected[::-1])


def test_layer_and_domain_strata_preserve_empty_cells() -> None:
    out = contingency(BIO, NUM, SITE, DOMAIN, (np.ones((2, 4)),))
    expected = np.zeros((2, 4, 4))
    expected[0, 0, 3] = expected[0, 1, 1] = expected[0, 2, 0] = expected[0, 3, 1] = 1
    expected[1, 0, 2] = expected[1, 1, 3] = expected[1, 2, 3] = expected[1, 3, 0] = 1
    np.testing.assert_array_equal(out, expected)


def test_direction_stratifies_only_when_requested() -> None:
    way = np.array([0, 0, 1, 1], dtype=np.int64)
    margins = (np.ones((2, 4)),)
    out = contingency(BIO, NUM, SITE, DOMAIN, margins, direction=way)
    expected = np.zeros((2, 8, 4))
    expected[0, 0, 3] = expected[0, 2, 1] = expected[0, 4, 0] = expected[0, 6, 1] = 1
    expected[1, 1, 2] = expected[1, 3, 3] = expected[1, 5, 3] = expected[1, 7, 0] = 1
    np.testing.assert_array_equal(out, expected)
    pooled = contingency(BIO, NUM, SITE, DOMAIN, margins)
    np.testing.assert_array_equal(out.reshape(2, 4, 2, 4).sum(axis=2), pooled)


def test_tied_quantiles_use_right_insertion_and_keep_empty_bin() -> None:
    bio = np.array([[1, 0, 1, 0]], dtype=np.bool_)
    num = np.array([[1, 0, 0, 0]], dtype=np.bool_)
    zeros = np.zeros(4, dtype=np.int64)
    out = contingency(bio, num, zeros, zeros, (np.array([[1.0, 1.0, 1.0, 2.0]]),), 2)
    expected = np.zeros((1, 4, 4))
    expected[0, 1] = [2, 0, 1, 1]
    np.testing.assert_array_equal(out, expected)


def test_two_margin_bins_are_joint_codes() -> None:
    full = np.ones((1, 4), dtype=np.bool_)
    first = np.array([[0.0, 1.0, 2.0, 3.0]])
    second = np.array([[3.0, 0.0, 2.0, 1.0]])
    zeros = np.zeros(4, dtype=np.int64)
    out = contingency(full, full, np.arange(4, dtype=np.int64), zeros, (first, second), 2)
    expected = np.zeros((4, 8, 4))
    for site, code in enumerate([1, 0, 3, 2]):
        expected[site, code, 3] = 1
    np.testing.assert_array_equal(out, expected)


def test_contingency_rejects_invalid_inputs() -> None:
    ones = np.ones((2, 4))
    bad: list[tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.int64], NDArray[np.int64], tuple[FloatArray, ...], int]] = [
        (BIO, NUM[:1], SITE, DOMAIN, (), 1),
        (BIO.astype(np.int64), NUM, SITE, DOMAIN, (), 1),
        (BIO, NUM, SITE[:3], DOMAIN, (), 1),
        (BIO, NUM, SITE, DOMAIN + 1, (ones,), 1),
        (BIO, NUM, SITE, DOMAIN, (ones[:1],), 1),
        (BIO, NUM, SITE, DOMAIN, (-ones,), 1),
        (BIO, NUM, SITE, DOMAIN, (ones * np.nan,), 1),
        (BIO, NUM, SITE, DOMAIN, (ones, ones, ones), 1),
        (BIO, NUM, SITE, DOMAIN, (ones,), 0),
        (BIO, NUM, SITE, DOMAIN, (), 2),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            contingency(*args)


def test_two_strata_hand_solved_ratios_and_support() -> None:
    counts = np.array(
        [[[6, 3, 3, 6], [2, 1, 3, 4]], [[4, 2, 2, 4], [2, 1, 3, 4]]], dtype=np.float64
    )
    result = mantel_haenszel(counts, _draws([[0, 1], [0, 1]]))
    np.testing.assert_allclose(result.odds.estimate, 148 / 43, rtol=1e-14)
    np.testing.assert_allclose(result.risk.estimate, 74 / 39, rtol=1e-14)
    assert result.odds.lo == pytest.approx(148 / 43) and result.odds.valid == 2
    assert (result.occupied, result.overlap_strata, result.events_supported) == (2, 2, 25)
    assert result.overlap_fraction == 1.0 and result.informative_fraction == 1.0


def test_overlap_differs_from_informative_with_empty_stratum() -> None:
    counts = np.array([[[2, 1, 1, 1], [4, 0, 3, 0], [5, 0, 0, 0], [0, 0, 0, 0]]], dtype=np.float64)
    result = mantel_haenszel(counts, _draws([[0], [0], [0]]))
    assert result.odds.estimate == pytest.approx(2.0)
    assert result.risk.estimate == pytest.approx(1.5)
    assert (result.occupied, result.overlap_strata, result.events_supported) == (3, 2, 2)
    assert result.overlap_fraction == pytest.approx(12 / 17)
    assert result.informative_fraction == pytest.approx(5 / 17)


def test_undefined_denominators_are_nan_and_counted() -> None:
    counts = np.array([[[5, 0, 0, 0]]], dtype=np.float64)
    result = mantel_haenszel(counts, _draws([[0], [0]]))
    assert np.isnan(result.odds.estimate) and np.isnan(result.risk.estimate)
    assert (result.odds.valid, result.odds.undefined) == (0, 2)
    assert np.isnan(result.odds.lo) and np.isnan(result.odds.hi)
    assert (result.overlap_strata, result.events_supported) == (0, 0)


def test_empty_table_has_undefined_fractions() -> None:
    result = mantel_haenszel(np.zeros((1, 2, 4)), _draws([[0], [0]]))
    assert result.occupied == 0
    assert np.isnan(result.overlap_fraction) and np.isnan(result.informative_fraction)


def test_resampled_intervals_match_replicate_oracle() -> None:
    counts = np.array([[[2, 1, 1, 2]], [[1, 2, 2, 1]]], dtype=np.float64)
    result = mantel_haenszel(counts, _draws([[0, 0], [1, 1], [0, 1]]))
    replicates = np.array([4.0, 0.25, 1.0])
    np.testing.assert_allclose(result.odds.lo, np.quantile(replicates, 0.025), rtol=1e-14)
    np.testing.assert_allclose(result.odds.hi, np.quantile(replicates, 0.975), rtol=1e-14)
    assert result.odds.estimate == pytest.approx(1.0)


def test_sliced_bootstrap_matches_per_replicate_brute_force() -> None:
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 6, size=(7, 3, 4)).astype(np.float64)
    draws = rng.integers(0, 7, size=(100, 7)).astype(np.uint16)
    result = mantel_haenszel(counts, draws)
    odds: list[float] = []
    risk: list[float] = []
    for row in draws:
        weight = np.bincount(row, minlength=7).astype(np.float64)
        a, b, c, d = np.tensordot(weight, counts, axes=1).T
        size = np.maximum(a + b + c + d, 1)
        odds.append(float(np.sum(a * d / size) / np.sum(b * c / size)))
        risk.append(float(np.sum(d * (a + b) / size) / np.sum(b * (c + d) / size)))
    for estimate, values in ((result.odds, odds), (result.risk, risk)):
        np.testing.assert_allclose(estimate.lo, np.quantile(values, 0.025), rtol=1e-12)
        np.testing.assert_allclose(estimate.hi, np.quantile(values, 0.975), rtol=1e-12)
        assert estimate.valid == 100 and estimate.undefined == 0


def test_mantel_haenszel_rejects_invalid_inputs() -> None:
    counts = np.ones((2, 1, 4))
    good = _draws([[0, 1]])
    with pytest.raises(ValueError):
        mantel_haenszel(counts, _draws([[0, 0, 0]]))
    with pytest.raises(ValueError):
        mantel_haenszel(counts, _draws([[0, 2]]))
    with pytest.raises(ValueError):
        mantel_haenszel(counts, np.zeros((0, 2), dtype=np.uint16))
    with pytest.raises(ValueError):
        mantel_haenszel(counts, good.astype(np.int64))
    with pytest.raises(ValueError):
        mantel_haenszel(np.ones((2, 4)), good)
    with pytest.raises(ValueError):
        mantel_haenszel(-counts, good)
    with pytest.raises(ValueError):
        mantel_haenszel(counts + 0.5, good)


def test_association_validates_support() -> None:
    interval = Estimate(1.0, 1.0, 1.0, 1, 0)
    with pytest.raises(ValueError):
        Association(interval, interval, 1, 2, 0.5, 0, 0.5)
    with pytest.raises(ValueError):
        Association(interval, interval, 2, 1, 1.5, 0, 0.5)
