import json
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.resampling import (
    draw_sites,
    interval,
    multiplicities,
    ordered_mean,
    rounded_sum,
    weighted_correlations,
    weighted_spearman,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_ordered_mean_preserves_left_to_right_cancellation() -> None:
    """Left fold: (1e16 + 1) rounds to 1e16, then -1e16 cancels it, leaving five unit terms; mean 5/8."""
    row = np.array([[1e16, 1.0, -1e16, 1.0, 1.0, 1.0, 1.0, 1.0]], dtype=np.float64)
    assert ordered_mean(row).tolist() == [5 / 8]


def test_missing_last_site() -> None:
    draws = np.array([[0, 0, 0]], dtype=np.uint16)
    out = multiplicities(draws)
    assert out.dtype == np.int64
    assert out.tolist() == [[3, 0, 0]]
    with pytest.raises(ValueError):
        multiplicities(np.array([[0, 3, 1]], dtype=np.uint16))
    with pytest.raises(ValueError):
        multiplicities(np.array([[3, 3, 3]], dtype=np.uint16))


def _oracle(draws: NDArray[np.uint16]) -> NDArray[np.int64]:
    out = np.zeros(draws.shape, dtype=np.int64)
    rows = np.repeat(np.arange(draws.shape[0]), draws.shape[1])
    np.add.at(out, (rows, draws.astype(np.int64).ravel()), 1)
    return out


@pytest.mark.parametrize(("name", "shape"), [("draws_167.npy", (5000, 167)), ("draws_183.npy", (1000, 183))])
def test_frozen_draws(name: str, shape: tuple[int, int]) -> None:
    draws = np.load(FIXTURES / name, allow_pickle=False)
    assert draws.shape == shape
    assert draws.dtype == np.uint16
    assert int(draws.max()) < shape[1]
    produced = draw_sites(shape[1], shape[0])
    assert produced.dtype == draws.dtype
    assert produced.tobytes() == draws.tobytes()
    counts = multiplicities(draws)
    assert counts.shape == shape
    assert (counts.sum(axis=1) == shape[1]).all()
    assert np.array_equal(counts, _oracle(draws))


def test_frozen_intervals() -> None:
    with open(FIXTURES / "utility.json", encoding="utf-8") as handle:
        summaries = json.load(handle)["summaries"]
    with np.load(FIXTURES / "replicates.npz", allow_pickle=False) as store:
        keys = sorted(store.files)
        assert len(keys) == 6
        for key in keys:
            expected = summaries[key]
            got = interval(expected["estimate"], store[key], expected["n_units"])
            assert got.estimate == expected["estimate"]
            for field in ("se", "ci_low", "ci_high"):
                assert getattr(got, field) == expected[field]
            for field in ("n_boot", "n_valid_draws", "n_degenerate_draws", "n_units"):
                assert getattr(got, field) == expected[field]
    with pytest.raises(ValueError):
        interval(0.0, np.array([0.0, math.inf]), 1)


def test_weighted_ranks() -> None:
    x = np.array([10.0, 20.0, 20.0, 30.0, 15.0])
    y = np.array([1.0, 3.0, 2.0, 3.0, 0.0])
    counts = np.array([[2, 1, 2, 1, 0], [0, 0, 0, 0, 0]], dtype=np.int64)
    out = weighted_spearman(x, y, counts)
    assert out[0] == 14.0 / math.sqrt(240.0)
    assert math.isnan(out[1])


def test_draw_width_fits_uint16() -> None:
    with pytest.raises(ValueError, match="65536"):
        multiplicities(np.zeros((1, 65537), dtype=np.uint16))
    draws = np.zeros((1, 65536), dtype=np.uint16)
    draws[0, -1] = 65535
    want = np.zeros((1, 65536), dtype=np.int64)
    want[0, 0], want[0, -1] = 65535, 1
    assert np.array_equal(multiplicities(draws), want)


def test_weighted_rank_count_overflow() -> None:
    x, y = np.array([1.0, 2.0]), np.array([2.0, 1.0])
    with pytest.raises(ValueError, match="overflow"):
        weighted_spearman(x, y, np.array([[2**62, 2**62]], dtype=np.int64))


def test_weighted_ranks_repeated_sample() -> None:
    """Weighted midrank correlation equals Pearson correlation of midranks of the literal expansion."""
    x = np.repeat([2.0, 1.0, 2.0, 3.0, 1.0, 2.0], 2)[::2]
    y = np.repeat([1.0, 2.0, 2.0, 1.0, 3.0, 3.0], 2)[::2]
    rows = [
        [1, 2, 3, 0, 1, 2],
        [0, 0, 0, 0, 0, 0],
        [0, 4, 0, 0, 0, 0],
        [3, 0, 0, 2, 0, 1],
        [2, 0, 2, 0, 0, 0],
        [0, 0, 1, 0, 3, 0],
        [1, 1, 1, 1, 1, 1],
    ]
    counts = np.repeat(np.array(rows, dtype=np.int64), 2, axis=1)[:, ::2]
    x.flags.writeable = False
    y.flags.writeable = False
    counts.flags.writeable = False

    def midranks(v: NDArray[np.float64]) -> NDArray[np.float64]:
        smaller = (v[None, :] < v[:, None]).sum(axis=1)
        tied = (v[None, :] == v[:, None]).sum(axis=1)
        out: NDArray[np.float64] = smaller + 0.5 * (tied + 1)
        return out

    want = np.full(len(rows), np.nan)
    for i, row in enumerate(rows):
        ex, ey = np.repeat(x, row), np.repeat(y, row)
        if ex.size < 2:
            continue
        centre = 0.5 * (ex.size + 1)
        da, db = midranks(ex) - centre, midranks(ey) - centre
        saa, sbb = float(da @ da), float(db @ db)
        if saa > 0.0 and sbb > 0.0:
            want[i] = float(da @ db) / math.sqrt(saa * sbb)
    got = weighted_spearman(x, y, counts)
    assert np.array_equal(got, want, equal_nan=True)
    assert np.isnan(got).tolist() == [False, True, True, False, True, False, False]
    assert got[5] == -1.0


def test_correlations_preserve_column_order() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    columns = (-x, np.ones(4), x.copy(), np.array([1.0, 1.0, 2.0, 3.0]))
    counts = np.array([[1, 1, 1, 1], [2, 2, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0]], dtype=np.int64)
    for v in (x, *columns):
        v.flags.writeable = False
    counts.flags.writeable = False
    nan, tied = math.nan, 4.5 / math.sqrt(22.5)
    want = ([-1.0, -1.0, nan, nan], [nan] * 4, [1.0, 1.0, nan, nan], [tied, nan, nan, nan])
    got = weighted_correlations(x, columns, counts)
    assert len(got) == 4
    for g, w in zip(got, want, strict=True):
        assert np.array_equal(g, np.array(w), equal_nan=True)
    back = weighted_correlations(x, columns[::-1], counts)
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(back, got[::-1], strict=True))
    for i, a in enumerate(got):
        assert a.base is None and not np.shares_memory(a, x) and not np.shares_memory(a, counts)
        assert not any(np.shares_memory(a, b) for b in got[i + 1 :])
    empty = weighted_correlations(x, columns, np.zeros((0, 4), dtype=np.int64))
    assert len(empty) == 4
    assert all(e.shape == (0,) and e.base is None for e in empty)


def test_correlations_reject_misalignment() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0])
    counts = np.ones((1, 4), dtype=np.int64)
    with pytest.raises(ValueError, match="columns"):
        weighted_correlations(x, (), counts)
    for bad in (x[:3], np.empty(0)):
        with pytest.raises(ValueError, match="equal length"):
            weighted_correlations(x, (x, bad), counts)
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="finite"):
            weighted_correlations(x, (x, x[::-1], np.array([1.0, value, 3.0, 4.0])), counts)


def test_rounded_sum_single_rounding() -> None:
    """Single rounding covers cancellation, ties-to-even and subnormal rounding."""
    half_ulp = 2.0**-53
    tiny = float(np.nextafter(0.0, 1.0))
    x = np.array(
        [
            [1e16, 1.0, -1e16],
            [1.0, half_ulp, 0.0],
            [1.0, half_ulp, tiny],
            [1.0, tiny, -1.0],
        ],
        dtype=np.float64,
    )
    x.setflags(write=False)
    expected = np.array([1.0, 1.0, np.nextafter(1.0, 2.0), tiny], dtype=np.float64)
    assert np.array_equal(rounded_sum(x), expected)
    assert rounded_sum(np.empty((0, 3), dtype=np.float64)).shape == (0,)


def test_rounded_sum_invalid_inputs() -> None:
    for bad in (
        np.ones(3, dtype=np.float64),
        cast(NDArray[np.float64], np.ones((2, 3), dtype=np.float32)),
        np.array([[1.0, 2.0], [math.nan, 1.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="finite two-dimensional float64"):
            rounded_sum(bad)
