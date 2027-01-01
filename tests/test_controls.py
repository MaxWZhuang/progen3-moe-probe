import math
from types import MappingProxyType
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.confounds import Estimate
from progen3_moe.analysis.controls import (
    Agreement,
    Dense,
    dense_contrasts,
    prefix_cancellation,
    prefix_diagnostics,
    regional_contrasts,
    score_agreement,
)
from progen3_moe.resampling import draw_sites
from progen3_moe.types import Draws, FloatArray, IntArray

COLUMNS = ("A_32", "C_ctx_32", "C_ctx_fixedW_32", "D_16", "C_ctx_16", "C_ctx_fixedW_16")
BASES = (COLUMNS[:3], COLUMNS[3:])
TERMS = ("U_recomp", "U_fixed", "dW_weight")


def _derive(w: FloatArray) -> dict[str, FloatArray]:
    v = {name: w[:, j] for j, name in enumerate(COLUMNS)}
    for base, recomputed, fixed in BASES:
        v["U_recomp_" + base] = v[base] - v[recomputed]
        v["U_fixed_" + base] = v[base] - v[fixed]
        v["dW_weight_" + base] = v[fixed] - v[recomputed]
    for term in TERMS:
        v["delta_" + term] = v[term + "_D_16"] - v[term + "_A_32"]
    return v


def _site_values(
    scores: FloatArray, site: IntArray, y: FloatArray, sigma: FloatArray, high_snr: bool
) -> tuple[list[int], FloatArray]:
    order = list(dict.fromkeys(site.tolist()))
    pairs: list[int] = []
    w = np.full((len(order), 6), np.nan)
    for k, s in enumerate(order):
        idx = np.flatnonzero(site == s)
        credit: list[list[float]] = []
        for a in range(idx.size):
            for b in range(a + 1, idx.size):
                i, j = idx[a], idx[b]
                gap = y[i] - y[j]
                cutoff = 2.0 * float(np.hypot(sigma[i], sigma[j])) if high_snr else 0.0
                if abs(gap) > cutoff:
                    credit.append(
                        [0.5 + 0.5 * float(np.sign(scores[i, c] - scores[j, c]) * np.sign(gap)) for c in range(6)]
                    )
        pairs.append(len(credit))
        if credit:
            w[k] = np.sum(credit, axis=0) / len(credit)
    return pairs, w


def _oracle_weights(site: IntArray, draws: Draws) -> FloatArray:
    levels = sorted(set(site.tolist()))
    order = list(dict.fromkeys(site.tolist()))
    counts = np.stack([np.bincount(r, minlength=len(levels)) for r in draws.astype(np.int64)])
    return counts.astype(np.float64)[:, [levels.index(s) for s in order]]


def _oracle_stats(v: FloatArray, weights: FloatArray) -> list[float]:
    finite = np.isfinite(v)
    if not finite.any():
        return [math.nan, math.nan, math.nan, 0, weights.shape[0]]
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = weights[:, finite] @ v[finite] / weights[:, finite].sum(axis=1)
    good = reps[np.isfinite(reps)]
    lo, hi = np.quantile(good, [0.025, 0.975], method="linear") if good.size else (math.nan, math.nan)
    return [float(v[finite].mean()), float(lo), float(hi), good.size, reps.size - good.size]


def _stats(e: Estimate) -> list[float]:
    return [e.estimate, e.lo, e.hi, e.valid, e.undefined]


@pytest.mark.parametrize("high_snr", [False, True])
def test_dense_matches_pairwise_oracle_with_shuffled_sites(high_snr: bool) -> None:
    rng = np.random.default_rng(7)
    site = rng.permutation(np.repeat(np.array([40, 3, 77, 12, 55], dtype=np.int64), [5, 3, 6, 4, 1]))
    n = site.size
    scores = rng.integers(0, 3, size=(n, 6)).astype(np.float64)
    y = rng.integers(0, 4, size=n).astype(np.float64)
    sigma = rng.uniform(0.2, 1.0, size=n)
    draws = rng.integers(0, 5, size=(64, 5)).astype(np.uint16)
    before = (scores.copy(), site.copy(), y.copy(), sigma.copy(), draws.copy())

    result = dense_contrasts(scores, site, y, sigma, draws, high_snr=high_snr)

    pairs, w = _site_values(scores, site, y, sigma, high_snr)
    weights = _oracle_weights(site, draws)
    expected = _derive(w)
    assert result.pairs.tolist() == pairs
    assert list(result.estimates) == list(expected)
    for key, v in expected.items():
        np.testing.assert_array_equal(_stats(result.estimates[key]), _oracle_stats(v, weights))
    for a, b in zip(before, (scores, site, y, sigma, draws), strict=True):
        np.testing.assert_array_equal(a, b)


def test_dense_hand_worked_single_site() -> None:
    col = np.array([0.0, 2.0, 1.0])
    zeros = np.zeros(3)
    scores = np.stack((col, zeros, np.array([0.0, 1.0, 2.0]), np.array([2.0, 1.0, 0.0]), col, zeros), axis=1)
    out = dense_contrasts(
        scores, np.full(3, 9, dtype=np.int64), np.array([0.0, 1.0, 2.0]), np.ones(3), np.zeros((4, 1), np.uint16)
    )
    third = 2.0 / 3.0
    expected = {
        "A_32": third, "C_ctx_32": 0.5, "C_ctx_fixedW_32": 1.0,
        "D_16": 0.0, "C_ctx_16": third, "C_ctx_fixedW_16": 0.5,
        "U_recomp_A_32": third - 0.5, "U_fixed_A_32": third - 1.0, "dW_weight_A_32": 0.5,
        "U_recomp_D_16": -third, "U_fixed_D_16": -0.5, "dW_weight_D_16": 0.5 - third,
        "delta_U_recomp": -third - (third - 0.5), "delta_U_fixed": -0.5 - (third - 1.0),
        "delta_dW_weight": 0.5 - third - 0.5,
    }
    assert out.pairs.tolist() == [3]
    assert set(out.estimates) == set(expected)
    for key, value in expected.items():
        assert out.estimates[key].estimate == pytest.approx(value, abs=1e-12)
        assert out.estimates[key].valid == 4


def test_dense_high_snr_mask_is_strict() -> None:
    scores = np.tile(np.array([[0.0], [1.0], [2.0]]), (1, 6))
    site = np.full(3, 1, dtype=np.int64)
    y = np.array([0.0, 10.0, 25.0])
    sigma = np.array([3.0, 4.0, 1.0])
    draws = np.zeros((2, 1), np.uint16)
    assert dense_contrasts(scores, site, y, sigma, draws).pairs.tolist() == [3]
    assert dense_contrasts(scores, site, y, sigma, draws, high_snr=True).pairs.tolist() == [2]


def test_dense_assay_ties_excluded_and_model_ties_half_credit() -> None:
    scores = np.zeros((3, 6))
    y = np.array([1.0, 1.0, 2.0])
    out = dense_contrasts(scores, np.zeros(3, dtype=np.int64), y, np.ones(3), np.zeros((2, 1), np.uint16))
    assert out.pairs.tolist() == [2]
    assert out.estimates["A_32"].estimate == 0.5


def test_dense_undefined_site_is_retained_in_draws() -> None:
    site = np.array([5, 5, 9, 9], dtype=np.int64)
    y = np.array([2.0, 2.0, 0.0, 1.0])
    scores = np.tile(np.array([[3.0], [4.0], [0.0], [1.0]]), (1, 6))
    draws = np.array([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=np.uint16)
    out = dense_contrasts(scores, site, y, np.ones(4), draws)
    assert out.pairs.tolist() == [0, 1]
    for key in ("A_32", "U_fixed_A_32", "delta_dW_weight"):
        e = out.estimates[key]
        assert (e.valid, e.undefined) == (3, 1)
    assert out.estimates["A_32"].estimate == 1.0
    assert out.estimates["U_fixed_A_32"].estimate == 0.0


def test_dense_all_undefined_reports_nan_with_counts() -> None:
    scores = np.zeros((2, 6))
    out = dense_contrasts(
        scores, np.zeros(2, dtype=np.int64), np.ones(2), np.ones(2), np.zeros((5, 1), np.uint16)
    )
    assert out.pairs.tolist() == [0]
    e = out.estimates["A_32"]
    assert math.isnan(e.estimate) and math.isnan(e.lo) and math.isnan(e.hi)
    assert (e.valid, e.undefined) == (0, 5)


def test_dense_rejects_invalid_inputs() -> None:
    scores = np.zeros((2, 6))
    site = np.zeros(2, dtype=np.int64)
    y = np.array([0.0, 1.0])
    sigma = np.ones(2)
    draws = np.zeros((2, 1), np.uint16)
    with pytest.raises(ValueError):
        dense_contrasts(scores, site, y, np.array([1.0, 0.0]), draws)
    with pytest.raises(ValueError):
        dense_contrasts(scores, site, np.array([0.0, np.nan]), sigma, draws)
    with pytest.raises(ValueError):
        dense_contrasts(scores[:, :5], site, y, sigma, draws)
    with pytest.raises(ValueError):
        dense_contrasts(scores, site, y, sigma, np.zeros((2, 2), np.uint16))


def _base(n: int) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    ids = np.zeros((n, 2, 17, 192, 2), dtype=np.uint8)
    ids[..., 1] = 1
    return ids.copy(), ids.copy()


def _site(*values: int) -> IntArray:
    return np.array(values, dtype=np.int64)


def test_prefix_swap_is_not_a_change_but_replacement_is() -> None:
    indices, reference = _base(1)
    indices[0, 0, 3, 20] = (1, 0)
    harm = np.zeros((1, 2, 191))
    harm[0, 0, 20] = 0.5
    draws = np.zeros((3, 1), np.uint16)
    swapped = prefix_cancellation(indices, reference, harm, _site(10), draws)
    assert (swapped.n, swapped.supported_sites, swapped.net, swapped.gross) == (0, 0, 0.0, 0.0)
    assert math.isnan(swapped.cancellation.estimate)
    assert (swapped.cancellation.valid, swapped.cancellation.undefined) == (0, 3)

    indices[0, 0, 3, 20] = (0, 2)
    changed = prefix_cancellation(indices, reference, harm, _site(10), draws)
    assert (changed.n, changed.supported_sites, changed.net, changed.gross) == (1, 1, 0.5, 0.5)
    assert changed.cancellation.estimate == 0.0


@pytest.mark.parametrize("first", [False, True])
def test_prefix_boundaries_are_exact(first: bool) -> None:
    indices, reference = _base(1)
    for d, pos in ((0, 10), (0, 11), (1, 179), (1, 180), (1, 190), (1, 191)):
        indices[0, d, 5, pos, 1] = 2
    harm = np.zeros((1, 2, 191))
    harm[0, 0, 10], harm[0, 0, 11] = 8.0, 1.0
    harm[0, 1, 179], harm[0, 1, 180], harm[0, 1, 190] = 16.0, 2.0, 4.0
    out = prefix_cancellation(indices, reference, harm, _site(10), np.zeros((2, 1), np.uint16), first=first)
    if first:
        assert (out.n, out.net, out.gross) == (2, 3.0, 3.0)
    else:
        assert (out.n, out.net, out.gross) == (3, 7.0, 7.0)


def test_prefix_signed_cancellation_with_resampling() -> None:
    indices, reference = _base(2)
    indices[:, 0, 0, 50, 1] = 2
    harm = np.zeros((2, 2, 191))
    harm[0, 0, 50], harm[1, 0, 50] = 1.0, -1.0
    draws = np.array([[0, 1], [1, 1], [0, 0], [0, 1]], dtype=np.uint16)
    out = prefix_cancellation(indices, reference, harm, _site(3, 8), draws)
    assert (out.n, out.supported_sites, out.net, out.gross) == (2, 2, 0.0, 2.0)
    assert out.cancellation.estimate == 1.0
    assert out.cancellation.lo == pytest.approx(0.0, abs=1e-12)
    assert out.cancellation.hi == pytest.approx(1.0, abs=1e-12)
    assert (out.cancellation.valid, out.cancellation.undefined) == (4, 0)

    same = harm.copy()
    same[1, 0, 50] = 1.0
    aligned = prefix_cancellation(indices, reference, same, _site(3, 8), draws)
    assert (aligned.net, aligned.gross) == (2.0, 2.0)
    assert aligned.cancellation.estimate == 0.0


def test_prefix_zero_denominator_is_undefined_not_zero() -> None:
    indices, reference = _base(2)
    indices[0, 0, 0, 50, 1] = 2
    harm = np.zeros((2, 2, 191))
    zero = prefix_cancellation(indices, reference, harm, _site(3, 8), np.zeros((2, 2), np.uint16))
    assert zero.n == 1 and zero.gross == 0.0
    assert math.isnan(zero.cancellation.estimate)
    assert (zero.cancellation.valid, zero.cancellation.undefined) == (0, 2)

    harm[0, 0, 50] = 1.0
    draws = np.array([[0, 1], [1, 1]], dtype=np.uint16)
    partial = prefix_cancellation(indices, reference, harm, _site(3, 8), draws)
    assert partial.cancellation.estimate == 0.0
    assert (partial.cancellation.valid, partial.cancellation.undefined) == (1, 1)


@pytest.mark.parametrize("first", [False, True])
def test_prefix_matches_event_oracle(first: bool) -> None:
    rng = np.random.default_rng(11)
    n = 10
    site = rng.integers(1, 189, size=n).astype(np.int64)
    indices, reference = _base(n)
    flip = rng.random(indices.shape[:-1]) < 0.5
    indices[flip] = indices[flip][..., ::-1]
    moved = rng.random(indices.shape[:-1]) < 0.002
    reference[moved] = np.array([0, 2], dtype=np.uint8)
    harm = rng.integers(-8, 9, size=(n, 2, 191)).astype(np.float64) / 8.0
    levels = np.unique(site)
    draws = rng.integers(0, levels.size, size=(40, levels.size)).astype(np.uint16)

    events: list[tuple[int, float]] = []
    for i in range(n):
        for d in range(2):
            start = site[i] + 1 if d == 0 else 190 - site[i]
            for t in range(int(start), 191):
                if any(
                    set(indices[i, d, layer, t].tolist()) != set(reference[i, d, layer, t].tolist())
                    for layer in range(17)
                ):
                    events.append((int(np.searchsorted(levels, site[i])), float(harm[i, d, t])))
                    if first:
                        break
    assert events

    out = prefix_cancellation(indices, reference, harm, site, draws, first=first)

    net = np.zeros(levels.size)
    gross = np.zeros(levels.size)
    for g, h in events:
        net[g] += h
        gross[g] += abs(h)
    assert out.n == len(events)
    assert out.supported_sites == len({g for g, _ in events})
    assert out.net == sum(h for _, h in events)
    assert out.gross == sum(abs(h) for _, h in events)
    reps = np.full(draws.shape[0], np.nan)
    for b, row in enumerate(draws.astype(np.int64)):
        counts = np.bincount(row, minlength=levels.size)
        if counts @ gross > 0:
            reps[b] = 1.0 - abs(counts @ net) / (counts @ gross)
    good = reps[np.isfinite(reps)]
    lo, hi = np.quantile(good, [0.025, 0.975])
    assert out.cancellation.estimate == pytest.approx(1.0 - abs(net.sum()) / gross.sum(), abs=1e-12)
    assert out.cancellation.lo == pytest.approx(float(lo), abs=1e-12)
    assert out.cancellation.hi == pytest.approx(float(hi), abs=1e-12)
    assert (out.cancellation.valid, out.cancellation.undefined) == (good.size, reps.size - good.size)


def test_prefix_column_layout() -> None:
    n = 64
    ids = np.arange(n)
    reference = np.zeros((n, 2, 17, 192, 2), np.uint8)
    reference[..., 1] = 1
    indices = reference.copy()
    indices[:, 0, 0, 100] = (0, 2)
    y = (-1.0) ** ids / (1 + ids)
    harm = np.zeros((n, 2, 191))
    harm[:, 0, 100] = y
    site = ids + 1
    draws = draw_sites(n)

    out = prefix_cancellation(indices, reference, harm, site, draws)

    counts = (draws[:, :, None] == ids).sum(axis=1).astype(np.float64)
    weights = counts[:, np.arange(n)]
    ratio = np.abs(weights @ y) / (weights @ np.abs(y))
    lo, hi = np.quantile(1 - ratio, [0.025, 0.975])
    assert out.cancellation.lo == float(lo)
    assert out.cancellation.hi == float(hi)


def test_prefix_rejects_invalid_inputs() -> None:
    indices, reference = _base(1)
    harm = np.zeros((1, 2, 191))
    draws = np.zeros((2, 1), np.uint16)
    with pytest.raises(ValueError):
        prefix_cancellation(indices[:, :, :16], reference, harm, _site(10), draws)
    duplicated = indices.copy()
    duplicated[0, 0, 0, 0] = (1, 1)
    with pytest.raises(ValueError):
        prefix_cancellation(duplicated, reference, harm, _site(10), draws)
    out_of_range = reference.copy()
    out_of_range[0, 0, 0, 0] = (0, 8)
    with pytest.raises(ValueError):
        prefix_cancellation(indices, out_of_range, harm, _site(10), draws)
    bad = harm.copy()
    bad[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        prefix_cancellation(indices, reference, bad, _site(10), draws)
    for value in (0, 189):
        with pytest.raises(ValueError):
            prefix_cancellation(indices, reference, harm, _site(value), draws)
    with pytest.raises(ValueError):
        prefix_cancellation(indices, reference, harm, _site(10), np.zeros((2, 2), np.uint16))


def _margins(n: int) -> NDArray[np.float32]:
    return np.zeros((n, 2, 17, 192), np.float32)


def _two_sites() -> tuple[
    NDArray[np.uint8], NDArray[np.uint8], FloatArray, IntArray, Draws, NDArray[np.float32]
]:
    indices, reference = _base(50)
    indices[:, 0, 4, 40] = (0, 2)
    margins = _margins(50)
    margins[:25, 0, 4, 40], margins[25:, 0, 4, 40] = 0.125, 0.75
    harm = np.zeros((50, 2, 191))
    harm[:25, 0, 40], harm[25:, 0, 40] = 0.1, -0.1
    draws = np.array([[0, 1], [0, 0], [1, 1]], np.uint16)
    return indices, reference, harm, np.repeat(_site(10, 20), 25), draws, margins


def _exact(e: Estimate | None, value: float, valid: int, undefined: int) -> None:
    assert e is not None
    assert (e.estimate, e.lo, e.hi, e.valid, e.undefined) == (value, value, value, valid, undefined)


def test_prefix_harm_curves() -> None:
    out = prefix_diagnostics(*_two_sites())
    assert isinstance(out.curves, MappingProxyType) and isinstance(out.strata, MappingProxyType)
    curve = out.curves["0"]
    assert (curve.positive, curve.negative, curve.levels) == (25, 25, 2)
    _exact(curve.auroc, 1.0, 1, 2)
    _exact(curve.average_precision, 1.0, 1, 2)
    assert (out.pooled.n, out.pooled.supported_sites) == (50, 2)
    assert out.pooled.cancellation.estimate == pytest.approx(1.0, abs=1e-12)
    for name in ("early", "single_layer"):
        assert out.strata[name].summary.n == 50
        assert out.strata[name].aurocs["0"] == 1.0
    for name in ("middle", "multi_layer"):
        assert out.strata[name].summary.n == 0
        assert out.strata[name].aurocs["0"] is None


def test_prefix_thresholds_and_ties() -> None:
    indices, reference = _base(50)
    indices[:, 0, 4, 40] = (0, 2)
    margins = _margins(50)
    margins[:, 0, 4, 40] = 0.5
    harm = np.zeros((50, 2, 191))
    harm[:, 0, 40] = np.concatenate(([0.05, 0.01], np.full(24, 0.2), np.full(24, -0.2)))
    site, draws = np.full(50, 10, np.int64), np.zeros((3, 1), np.uint16)
    out = prefix_diagnostics(indices, reference, harm, site, draws, margins)
    sizes = (("0", (26, 24)), ("0.01", (25, 25)), ("0.05", (24, 26)))
    for name, size in sizes:
        assert (out.curves[name].positive, out.curves[name].negative) == size
    for name in ("0", "0.05"):
        assert out.curves[name].auroc is None and out.curves[name].average_precision is None
    tied = out.curves["0.01"]
    assert tied.levels == 1
    _exact(tied.auroc, 0.5, 3, 0)
    _exact(tied.average_precision, 0.5, 3, 0)


def test_prefix_strata_and_post_window() -> None:
    indices, reference = _base(10)
    sets = ([4], [5], [11], [12], [16], [0], [4, 5], [3, 4], [11, 12], [5, 11])
    for row, layers in enumerate(sets):
        indices[row, 0, layers, 40] = (0, 2)
    harm = np.zeros((10, 2, 191))
    harm[:, 0, 40] = np.arange(1.0, 11.0)
    out = prefix_diagnostics(
        indices, reference, harm, np.full(10, 10, np.int64), np.zeros((2, 1), np.uint16), _margins(10)
    )
    names = ("early", "middle", "late", "mixed", "single_layer", "multi_layer")
    assert set(out.strata) == set(names)
    totals = [(out.strata[k].summary.n, out.strata[k].summary.net) for k in names]
    assert totals == [(3, 15.0), (3, 15.0), (2, 9.0), (2, 16.0), (6, 21.0), (4, 34.0)]

    indices, reference, harm, site, draws, margins = _two_sites()
    indices[:, 0, 4, 70] = (0, 2)
    harm[:, 0, 70] = -2 * harm[:, 0, 40]
    first = prefix_diagnostics(indices, reference, harm, site, draws, margins)
    every = prefix_diagnostics(indices, reference, harm, site, draws, margins, first=False)
    _exact(first.curves["0"].auroc, 1.0, 1, 2)
    _exact(first.curves["suffix_positive"].auroc, 0.0, 1, 2)
    assert "suffix_positive" not in every.curves
    assert (first.pooled.n, every.pooled.n) == (50, 100)
    curve = every.curves["0"]
    assert (curve.positive, curve.negative, curve.levels) == (50, 50, 3)
    assert curve.auroc is not None and curve.auroc.estimate == pytest.approx(0.625, abs=1e-12)

    indices, reference = _base(7)
    for row, d, t in ((0, 0, 11), (1, 0, 10), (2, 1, 180), (3, 1, 179), (4, 0, 190), (5, 0, 191)):
        indices[row, d, 1, t] = (0, 2)
    for t in (20, 30, 40):
        indices[6, 0, [2, 7], t] = (0, 2)
    site, draws = np.full(7, 10, np.int64), np.zeros((2, 1), np.uint16)
    args = (reference, np.ones((7, 2, 191)), site, draws, _margins(7))
    hits = [prefix_diagnostics(indices, *args, first=f).pooled for f in (True, False)]
    assert [(p.n, p.net) for p in hits] == [(4, 4.0), (6, 6.0)]


def test_prefix_margin_contract() -> None:
    indices, reference, harm, site, draws, margins = _two_sites()
    wrong = (
        margins.astype(np.float64),
        margins.astype(np.float16),
        margins[:-1],
        margins[:, 0],
        margins[:, :, :16],
        np.zeros((50, 2, 17, 191), np.float32),
    )
    for bad in wrong:
        with pytest.raises(ValueError):
            prefix_diagnostics(indices, reference, harm, site, draws, cast("NDArray[np.float32]", bad))
    for value in (np.nan, np.inf, -np.inf):
        hit = margins.copy()
        hit[0, 0, 4, 40] = value
        with pytest.raises(ValueError):
            prefix_diagnostics(indices, reference, harm, site, draws, hit)


def _agreement_inputs() -> tuple[FloatArray, FloatArray, IntArray]:
    rng = np.random.default_rng(3)
    x = rng.normal(size=160)
    y = rng.normal(size=160)
    return x, y, np.repeat(np.arange(16, dtype=np.int64), 10)


def test_agreement_preserves_pair_reduction_order() -> None:
    x, y, site = _agreement_inputs()
    e = x - y
    squares: list[np.float64] = []
    for s in range(16):
        block = e[site == s]
        for i in range(10):
            for j in range(i + 1, 10):
                squares.append(np.float64((block[i] - block[j]) ** 2))
    result: Agreement = score_agreement(x, y, site)
    assert float(np.sqrt(np.mean(squares))).hex() == "0x1.eb057aa416754p+0"
    assert result.pair_rms.hex() == "0x1.eb057aa416754p+0"
    raw = math.sqrt(sum(float(v) ** 2 for v in e) / 160)
    centered = 0.0
    for s in range(16):
        block = e[site == s]
        centered += sum(float(v - block.mean()) ** 2 for v in block)
    assert result.rms == pytest.approx(raw, rel=0, abs=1e-14)
    assert result.mae == pytest.approx(sum(abs(float(v)) for v in e) / 160, rel=0, abs=1e-14)
    assert result.site_rms == pytest.approx(math.sqrt(centered / 160), rel=0, abs=1e-14)


def test_agreement_zero_and_invalid_support() -> None:
    x, _, site = _agreement_inputs()
    same = score_agreement(x, x.copy(), site)
    assert same.rho == 1.0
    assert (same.rms, same.mae, same.pair_rms) == (0.0, 0.0, 0.0)
    flat = score_agreement(np.ones(160), x, site)
    assert math.isnan(flat.rho)
    assert math.isnan(flat.r)
    with pytest.raises(ValueError):
        score_agreement(x[:159], x[:159], site[:159])


def test_decimal_site_constants_have_no_within_correlation() -> None:
    x = np.repeat(np.tile([0.1, 0.2, 0.3, 0.4], 4), 10)
    y = np.arange(160.0)
    result = score_agreement(x, y, np.repeat(np.arange(16, dtype=np.int64), 10))
    assert math.isnan(result.site_rho)
    assert math.isnan(result.site_r)


def test_regional_contrasts_use_sorted_draws_and_population_weights() -> None:
    positions = np.arange(16, 0, -1, dtype=np.int64)
    zones = ["switch"] * 4 + ["other_G"] * 8 + ["HVR"] * 4
    values = np.array(
        [3.0, -1.5, 2.25, 0.5, 4.0, 1.0, -2.0, 0.75, 5.5, 2.0, -0.25, 1.25, 6.0, 3.5, 0.0, -4.0]
    )
    weights = {"switch": 35 / 152, "other_G": 107 / 152, "HVR": 10 / 152}
    order = np.argsort(positions)
    sorted_values = values[order]
    sorted_zones = [zones[k] for k in order]
    rows = [np.arange(16)] + [np.full(16, 0)] * 2 + [np.full(16, 15)]
    rows += [np.array([0, 1, 4, 5, 8, 9, 12, 13, 15, 14, 3, 2, 6, 7, 10, 11]), np.arange(15, -1, -1)]
    rows += [np.array([0, 0, 1, 1, 4, 4, 5, 5, 6, 6, 2, 2, 3, 3, 7, 7])]
    draws = np.stack(rows, axis=0).astype(np.uint16)
    result = Dense(np.ones(16, dtype=np.int64), {}, {"test": values})
    out = regional_contrasts(result, positions, zones, draws)["test"]
    means = {z: float(np.mean([v for v, q in zip(sorted_values, sorted_zones) if q == z])) for z in weights}
    point = sum(weights[z] * means[z] for z in weights)
    assert out.switch == pytest.approx(means["switch"], rel=0, abs=1e-14)
    assert out.other_g == pytest.approx(means["other_G"], rel=0, abs=1e-14)
    assert out.hvr == pytest.approx(means["HVR"], rel=0, abs=1e-14)
    mass = [weights[q] / sorted_zones.count(q) for q in sorted_zones]
    replicates: list[float] = []
    for row in draws.tolist():
        num = sum(mass[k] * float(sorted_values[k]) for k in row)
        den = sum(mass[k] for k in row)
        replicates.append(num / den)

    def type7(p: float) -> float:
        ordered = sorted(replicates)
        h = (len(ordered) - 1) * p
        k = math.floor(h)
        upper = ordered[min(k + 1, len(ordered) - 1)]
        return ordered[k] + (h - k) * (upper - ordered[k])

    assert out.weighted.valid == draws.shape[0]
    assert out.weighted.undefined == 0
    assert out.weighted.estimate == pytest.approx(point, rel=0, abs=1e-14)
    assert out.weighted.lo == pytest.approx(type7(0.025), rel=0, abs=1e-14)
    assert out.weighted.hi == pytest.approx(type7(0.975), rel=0, abs=1e-14)
    with pytest.raises(ValueError):
        regional_contrasts(result, positions, ["switch"] * 8 + ["other_G"] * 8, draws)
    with pytest.raises(ValueError):
        regional_contrasts(Dense(np.zeros(16, dtype=np.int64), {}, {"test": values}), positions, zones, draws)


def test_strided_population_estimates_are_contiguous_order() -> None:
    x = (np.arange(96, dtype=np.float64).reshape(16, 6) % 5)[:, 1]
    zones = ["switch"] * 4 + ["other_G"] * 8 + ["HVR"] * 4
    positions = np.arange(1, 17, dtype=np.int64)
    draws = np.arange(16, dtype=np.uint16)[None]
    pairs = np.ones(16, dtype=np.int64)
    assert not x.flags.c_contiguous
    for v in (x, x.copy()):
        out = regional_contrasts(Dense(pairs, {}, {"test": v}), positions, zones, draws)["test"]
        assert out.weighted.estimate.hex() == "0x1.d9e50d79435e5p+0"
