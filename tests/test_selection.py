import math
from dataclasses import replace
from typing import cast

import numpy as np
import pytest

from progen3_moe.analysis.selection import AssaySelection, assay_shortlist, compare_shortlists
from progen3_moe.types import Draws, FloatArray, IntArray


def _f(x: list[float]) -> FloatArray:
    return np.array(x, dtype=np.float64)


def _i(x: list[int]) -> IntArray:
    return np.array(x, dtype=np.int64)


def _d(x: list[list[int]]) -> Draws:
    return np.array(x, dtype=np.uint16)


IDS = ["a", "b", "c", "d"]
REF = _f([4, 3, 2, 1])
ARM = _f([4, 2, 3, 1])
Y = _f([1, 2, 3, 4])
OWN_SITE = _i([0, 1, 2, 3])


def test_hand_worked_distinct_sites_with_degenerate_draw() -> None:
    out = compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, _d([[0, 1, 2, 3], [0, 0, 0, 0]]), k=2)
    assert out.turnover == 1
    assert out.jaccard.estimate == 1 / 3
    assert (out.jaccard.n_valid_draws, out.jaccard.n_degenerate_draws, out.jaccard.n_units) == (1, 1, 4)
    assert math.isnan(out.jaccard.se)
    assert out.weighted.estimate == 0.5
    assert (out.weighted.n_boot, out.weighted.n_valid_draws) == (2, 2)
    assert out.weighted.se == pytest.approx(math.sqrt(0.125), abs=1e-15)
    assert out.deduplicated.estimate == 0.5
    assert (out.deduplicated.n_valid_draws, out.deduplicated.n_degenerate_draws) == (1, 1)


def test_all_draws_collapse_to_one_site() -> None:
    out = compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, _d([[0, 0, 0, 0], [3, 3, 3, 3]]), k=2)
    for part in (out.jaccard, out.deduplicated):
        assert (part.n_valid_draws, part.n_degenerate_draws) == (0, 2)
        assert math.isnan(part.se) and math.isnan(part.ci_low) and math.isnan(part.ci_high)
    assert out.weighted.n_valid_draws == 2
    assert out.jaccard.estimate == 1 / 3


def test_fractional_boundary_mass() -> None:
    site = _i([0, 0, 0, 1])
    draws = _d([[0, 0], [0, 0]])
    out = compare_shortlists(IDS, REF, _f([2, 3, 4, 1]), Y, site, draws, k=2)
    assert out.turnover == 1
    assert out.jaccard.estimate == 1 / 3
    assert out.weighted.estimate == 1.0
    assert out.weighted.se == 0.0
    assert out.weighted.ci_low == pytest.approx(4 / 3, abs=1e-15)
    assert out.weighted.ci_high == pytest.approx(4 / 3, abs=1e-15)
    assert out.deduplicated.estimate == 1.0
    assert out.deduplicated.ci_low == pytest.approx(1.0, abs=1e-15)
    assert out.jaccard.ci_low == pytest.approx(1 / 3, abs=1e-15)


def test_ties_break_by_ascending_id() -> None:
    ids = ["d", "c", "b", "a"]
    flat = _f([1, 1, 1, 1])
    draws = _d([[0, 1, 2, 3], [3, 2, 1, 0]])
    same = compare_shortlists(ids, flat, _f([5, 5, 0, 0]), Y, OWN_SITE, draws, k=2)
    assert same.turnover == 2
    assert same.jaccard.estimate == 0.0
    assert same.weighted.estimate == -2.0
    assert same.deduplicated.estimate == -2.0
    tied = compare_shortlists(ids, flat, _f([0, 0, 5, 5]), Y, OWN_SITE, draws, k=2)
    assert tied.turnover == 0
    assert tied.jaccard.estimate == 1.0
    assert tied.weighted.estimate == 0.0


def test_identical_scorings_give_zero_difference() -> None:
    rng = np.random.default_rng(0)
    site = _i([0, 0, 1, 1, 2, 2])
    draws = rng.integers(0, 3, size=(8, 3)).astype(np.uint16)
    ids = list("uvwxyz")
    scores = _f([0.3, 0.1, 0.9, 0.5, 0.7, 0.2])
    out = compare_shortlists(ids, scores, scores.copy(), _f([1, 2, 3, 4, 5, 6]), site, draws, k=2)
    assert out.turnover == 0
    assert out.jaccard.estimate == 1.0
    assert out.jaccard.ci_low == 1.0 and out.jaccard.ci_high == 1.0
    assert out.weighted.estimate == 0.0 and out.weighted.ci_high == 0.0
    assert out.deduplicated.estimate == 0.0 and out.deduplicated.ci_low == 0.0


def test_permutation_and_site_relabel_invariance() -> None:
    rng = np.random.default_rng(1)
    ids = list("uvwxyz")
    ref = _f([0.3, 0.1, 0.9, 0.5, 0.7, 0.2])
    arm = _f([0.4, 0.8, 0.1, 0.5, 0.6, 0.2])
    y = _f([1, 2, 3, 4, 5, 6])
    site = _i([0, 0, 1, 1, 2, 2])
    draws = rng.integers(0, 3, size=(8, 3)).astype(np.uint16)
    base = compare_shortlists(ids, ref, arm, y, site, draws, k=2)
    perm = np.array([4, 2, 5, 0, 3, 1])
    shuffled = compare_shortlists([ids[j] for j in perm], ref[perm], arm[perm], y[perm], site[perm], draws, k=2)
    relabeled = compare_shortlists(ids, ref, arm, y, _i([-5, -5, 10, 10, 99, 99]), draws, k=2)
    assert shuffled == base
    assert relabeled == base


def test_invalid_inputs() -> None:
    draws = _d([[0, 1, 2, 3]])
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, OWN_SITE.astype(np.int32), draws, k=2)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, _i([0, 1, 2]), draws, k=2)
    with pytest.raises(ValueError):
        compare_shortlists([], _f([]), _f([]), _f([]), _i([]), _d([[0]]), k=1)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, _d([[0, 1, 2]]), k=2)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, draws.astype(np.int64), k=2)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, draws, k=0)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, draws, k=5)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, ARM, Y, OWN_SITE, draws, k=True)
    with pytest.raises(ValueError):
        compare_shortlists(IDS, REF, _f([4, math.nan, 3, 1]), Y, OWN_SITE, draws, k=2)
    with pytest.raises(ValueError):
        compare_shortlists(["a", "a", "c", "d"], REF, ARM, Y, OWN_SITE, draws, k=2)


def test_shared_site_shortlists() -> None:
    """Reference order a, c, b, e, d, f and arm order a, d, b, e, c, f, k = 3, fractional cutoff.
    Four draw patterns, each repeated ten times, give arm minus reference shifts 0, 4, -5 and 1.5,
    so each interval endpoint is the extreme replicate.
    """
    ids = ["e", "b", "f", "a", "d", "c"]
    site = _i([7, -2, 7, 7, 30, -2])
    ref = _f([2, 2, 1, 3, 1, 3])
    arm = _f([2, 2, 1, 3, 3, 1])
    y = _f([12, 1, 8, 2, 21, 6])
    draws = np.tile(_d([[1, 1, 1], [0, 0, 2], [0, 0, 0], [0, 1, 1]]), (10, 1))
    out = compare_shortlists(ids, ref, arm, y, site, draws, k=3)
    assert out.turnover == 1
    assert out.jaccard.estimate == 0.5
    assert out.weighted.estimate == 8.0 - 3.0
    assert out.deduplicated.estimate == 8.0 - 3.0
    assert out.weighted.n_boot == 40
    for part, valid in ((out.weighted, 40), (out.jaccard, 30), (out.deduplicated, 30)):
        assert (part.n_valid_draws, part.n_degenerate_draws, part.n_units) == (valid, 40 - valid, 3)
    assert (out.weighted.ci_low, out.weighted.ci_high) == (-5.0, 4.0)
    assert (out.jaccard.ci_low, out.jaccard.ci_high) == (0.5, 1.0)
    assert (out.deduplicated.ci_low, out.deduplicated.ci_high) == (0.0, 2.0)


ASSAY_IDS = list("fhdaecbg")
ASSAY_SITE = _i([188, 50, 166, 2, 188, 166, 167, 2])
ASSAY_REF = _f([2, 0.5, 7, 9, 3, 7, 8, 1])
ASSAY_ARM = _f([7, 0, 8, 9, 7, 2, 1, 3])
ASSAY_Y = _f([-1.3, 2.9, 6.3, 3.1, 4.1, 1.7, -2.2, 0.7])
ASSAY_DRAWS = _d([[0, 1, 2, 3, 4], [4, 4, 4, 4, 4], [0, 0, 2, 2, 3], [1, 2, 2, 4, 4], [0, 0, 0, 1, 2]])


def _assay(
    ids: list[str] = ASSAY_IDS,
    y: FloatArray = ASSAY_Y,
    site: IntArray = ASSAY_SITE,
    draws: Draws = ASSAY_DRAWS,
    k: int = 3,
) -> AssaySelection:
    return assay_shortlist(ids, ASSAY_REF, ASSAY_ARM, y, site, draws, k)


def _rank(ids: list[str], score: FloatArray) -> list[int]:
    return sorted(range(len(ids)), key=lambda i: (-score[i], ids[i]))


def _mass(y: FloatArray, w: IntArray, order: list[int], width: float) -> float:
    consumed = 0
    allocations: list[float] = []
    for i in order:
        allocations.append(max(0.0, min(float(w[i]), width - consumed)))
        consumed += int(w[i])
    return float(y[order] @ np.array(allocations, dtype=np.float64) / width)


def _first_k(y: FloatArray, w: IntArray, order: list[int], k: int) -> float:
    return float(np.mean(y[order][w[order] > 0][:k]))


def _oracle(
    ids: list[str], ref: FloatArray, arm: FloatArray, y: FloatArray, site: IntArray, draws: Draws, k: int
) -> tuple[list[float], list[float], int]:
    slot = np.unique(site, return_inverse=True)[1]
    by_ref, by_arm = _rank(ids, ref), _rank(ids, arm)
    wide: list[float] = []
    dedup: list[float] = []
    for row in draws:
        w = np.bincount(row, minlength=slot.max() + 1)[slot].astype(np.int64)
        width = k * int(w.sum()) / len(ids)
        wide.append(_mass(y, w, by_arm, width) - _mass(y, w, by_ref, width))
        if np.count_nonzero(w) >= k:
            dedup.append(_first_k(y, w, by_arm, k) - _first_k(y, w, by_ref, k))
    probs = [0.025, 0.975]
    return (
        np.quantile(wide, probs, method="linear").tolist(),
        np.quantile(dedup, probs, method="linear").tolist(),
        len(dedup),
    )


def test_assay_shortlist_scrambled_panel() -> None:
    out = _assay()
    assert (out.turnover, out.max_same_site, out.min_cross_site, out.valid_dedup) == (2, 1, 1, 4)
    assert out.g_contribution.hex() == ((6.3 - 1.7) / 3).hex()
    assert out.hvr_contribution.hex() == ((4.1 + 2.2) / 3).hex()
    assert out.estimate.hex() == float(np.mean([3.1, 6.3, 4.1]) - np.mean([3.1, -2.2, 1.7])).hex()
    assert abs(out.g_contribution + out.hvr_contribution - out.estimate) < 1e-12
    wide, dedup, valid = _oracle(ASSAY_IDS, ASSAY_REF, ASSAY_ARM, ASSAY_Y, ASSAY_SITE, ASSAY_DRAWS, 3)
    assert [out.quantile_low, out.quantile_high] == wide
    assert [out.dedup_low, out.dedup_high] == dedup
    assert out.valid_dedup == valid
    assert out.quantile_low <= out.quantile_high and out.dedup_low <= out.dedup_high
    assert all(type(v) is int for v in (out.turnover, out.max_same_site, out.min_cross_site, out.valid_dedup))
    assert all(isinstance(v, float) for v in (out.estimate, out.g_contribution, out.hvr_contribution))


def test_assay_selection_excludes_point_is_strict() -> None:
    out = _assay()
    below = float(np.nextafter(out.dedup_low, -np.inf))
    above = float(np.nextafter(out.dedup_high, np.inf))
    for estimate, excluded in ((out.dedup_low, False), (out.dedup_high, False), (below, True), (above, True)):
        assert replace(out, estimate=estimate).excludes_point == excluded


def test_assay_shortlist_identity_contrast() -> None:
    out = assay_shortlist(ASSAY_IDS, ASSAY_REF, ASSAY_REF.copy(), ASSAY_Y, ASSAY_SITE, ASSAY_DRAWS, 3)
    assert (out.turnover, out.max_same_site, out.min_cross_site, out.valid_dedup) == (0, 0, 0, 4)
    flat = (out.estimate, out.g_contribution, out.hvr_contribution)
    assert all(v == 0.0 for v in (*flat, out.quantile_low, out.quantile_high, out.dedup_low, out.dedup_high))
    assert not out.excludes_point


def test_assay_contributions_sum_in_input_order() -> None:
    """Entrant outcomes sum to 1.0 in input order and cancel to 0.0 in rank order."""
    y = _f([1e16, -1e16, 1.0, 0.0, 0.0, 0.0])
    ref, arm = _f([1, 2, 3, 9, 8, 7]), _f([3, 1, 2, 0, -1, -2])
    site = _i([10, 20, 30, 10, 20, 40])
    out = assay_shortlist(list("abcdef"), ref, arm, y, site, _d([[0, 1, 2, 3]]), k=3)
    assert (out.turnover, out.max_same_site, out.min_cross_site) == (3, 2, 1)
    assert out.g_contribution.hex() == "0x1.5555555555555p-2"
    assert out.hvr_contribution == 0.0
    assert out.estimate == 0.0


def test_assay_shortlist_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        _assay(site=cast(IntArray, ASSAY_SITE.astype(np.int32)))
    with pytest.raises(ValueError):
        _assay(site=ASSAY_SITE[:-1])
    with pytest.raises(ValueError):
        _assay(site=np.where(ASSAY_SITE == 2, 1, ASSAY_SITE))
    with pytest.raises(ValueError):
        _assay(site=np.where(ASSAY_SITE == 188, 189, ASSAY_SITE))
    with pytest.raises(ValueError):
        _assay(draws=cast(Draws, ASSAY_DRAWS.astype(np.int64)))
    with pytest.raises(ValueError):
        _assay(draws=ASSAY_DRAWS[:, :4])
    with pytest.raises(ValueError):
        _assay(draws=np.where(ASSAY_DRAWS == 0, 5, ASSAY_DRAWS).astype(np.uint16))
    with pytest.raises(ValueError):
        _assay(draws=_d([[4, 4, 4, 4, 4]]))
    with pytest.raises(ValueError):
        _assay(y=_f([-1.3, math.nan, 6.3, 3.1, 4.1, 1.7, -2.2, 0.7]))
    with pytest.raises(ValueError):
        _assay(ids=["a"] * 8)
    with pytest.raises(ValueError):
        _assay(k=0)
    with pytest.raises(ValueError):
        _assay(k=9)


def test_fractional_width_mass_hand_value() -> None:
    """Weights 1, 2, 3 at width 5/2 allocate 1, 3/2, 0 so the mass is (10 + 30) / (5/2)."""
    assert _mass(_f([10, 20, 30]), _i([1, 2, 3]), [0, 1, 2], 2.5) == 16.0


def test_assay_shortlist_large_fractional_panel_matches_scalar_reference() -> None:
    """171 ids, 19 unequal sites and cutoff 50. Four of the seven draws repeat sites."""
    n, sites, k = 171, 19, 50
    i = np.arange(n, dtype=np.int64)
    site = 7 * np.where(i == n - 1, 0, i % sites) % sites + 2
    t = np.linspace(0.0, 1.0, n)
    y = 3.7 * t**3 - 2.1 * t**2 + 0.3 * t - 0.45
    ref = ((37 * i) % n).astype(np.float64)
    arm = np.flip(((11 * i + 17) % n).astype(np.float64))
    r, j = np.arange(7, dtype=np.int64)[:, None], np.arange(sites, dtype=np.int64)[None, :]
    draws: Draws = (((r + 2) * (j // (1 + r % 3)) + r) % sites).astype(np.uint16)
    ids = [f"p{x:03d}" for x in range(n)]
    out = assay_shortlist(ids, ref, arm, y, site, draws, k)
    wide, dedup, valid = _oracle(ids, ref, arm, y, site, draws, k)
    assert [out.quantile_low, out.quantile_high] == wide
    assert [out.dedup_low, out.dedup_high] == dedup
    assert out.valid_dedup == valid == 7
    assert out.quantile_low < out.quantile_high and out.dedup_low < out.dedup_high
