import json
from itertools import combinations, permutations
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from progen3_moe.analysis.contextual import exact_preference, pooled_scores, window
from progen3_moe.types import Direction, FloatArray

_FIXTURE = Path(__file__).parent / "fixtures" / "permutation.json"
_RAW = json.loads(_FIXTURE.read_text(encoding="utf-8"))
_OUTCOME = np.asarray(_RAW["outcome"], dtype=np.float64)
_CASES = _RAW["cases"]
_TIED_SCORE = np.array([3, 3, 1, 2, 5, 5, 5, 0, 4, 1, 2, 6, 6], dtype=np.float64)


def test_fixture_has_nine_cases() -> None:
    assert len(_CASES) == 9


@pytest.mark.parametrize("index", range(9))
def test_stored_exact_outputs(index: int) -> None:
    case = _CASES[index]
    want = case["expected"]
    got = exact_preference(_OUTCOME, np.asarray(case["score"], dtype=np.float64))
    assert got.comparable_pairs == want["comparable_pairs"]
    assert got.n_distinct_labelings == want["n_distinct_labelings"] == want["expected_distinct_labelings"]
    assert got.n_splits == want["n_splits"]
    assert got.W_p_two_sided == want["W_p_two_sided"]
    assert got.rho_p_two_sided == want["rho_p_two_sided"]
    assert got.auroc_p_two_sided == want["auroc_p_two_sided"]
    assert got.mann_whitney_u == want["mann_whitney_u"]
    assert got.W == want["W"]
    assert got.auroc == want["auroc"]
    assert abs(got.rho - want["rho"]) <= 1e-12


@pytest.mark.parametrize("index", range(9))
def test_positive_affine_maps_leave_result_unchanged(index: int) -> None:
    score = np.asarray(_CASES[index]["score"], dtype=np.float64)
    assert exact_preference(_OUTCOME * 8.0 + 3.0, score * 0.5 - 2.0) == exact_preference(_OUTCOME, score)


def test_perfect_separation_closed_form() -> None:
    outcome = np.array([0, 1, 2, 3] + [4] * 9, dtype=np.float64)
    got = exact_preference(outcome, np.arange(13, dtype=np.float64))
    assert got.W == 1.0
    assert got.W_p_two_sided == 2 / 17160
    assert got.auroc == 1.0
    assert got.mann_whitney_u == 36.0
    assert got.auroc_p_two_sided == 2 / 715


def _oracle_ranks(v: FloatArray) -> FloatArray:
    """Midranks of each row of a (rows, 13) array by pairwise comparison."""
    less = (v[:, None, :] < v[:, :, None]).sum(axis=2)
    equal = (v[:, None, :] == v[:, :, None]).sum(axis=2)
    return np.asarray(less + 0.5 * (equal + 1), dtype=np.float64)


def _oracle_w(y: FloatArray, s: FloatArray) -> FloatArray:
    dy = y[:, :, None] - y[:, None, :]
    ds = s[:, None] - s[None, :]
    upper = np.triu(np.ones((13, 13), dtype=bool), 1)
    comparable = upper[None, :, :] & (dy != 0.0)
    credit = np.where(ds == 0.0, 0.5, (dy * ds > 0.0).astype(np.float64))
    return np.asarray((comparable * credit).sum(axis=(1, 2)) / comparable.sum(axis=(1, 2)), dtype=np.float64)


def _oracle_rho(y: FloatArray, s: FloatArray) -> FloatArray:
    ry = _oracle_ranks(y)
    rs = _oracle_ranks(s[None, :])[0]
    cy = ry - ry.mean(axis=1, keepdims=True)
    cs = rs - rs.mean()
    return np.asarray((cy * cs).sum(axis=1) / np.sqrt((cy * cy).sum(axis=1) * (cs * cs).sum()), dtype=np.float64)


def _oracle_u(is_low: npt.NDArray[np.bool_], s: FloatArray) -> FloatArray:
    gain = (s[:, None] > s[None, :]) + 0.5 * (s[:, None] == s[None, :])
    pair = (~is_low)[:, :, None] & is_low[:, None, :]
    return np.asarray((pair * gain[None, :, :]).sum(axis=(1, 2)), dtype=np.float64)


def test_tied_scores_against_brute_force() -> None:
    s = _TIED_SCORE
    top = 4.0
    lows = np.array([0.0, 3.0, 2.0, 1.0])
    obs_pos = tuple(int(k) for k in np.flatnonzero(_OUTCOME < top))

    perms = np.array(list(permutations(range(13), 4)), dtype=np.int64)
    assert obs_pos in set(map(tuple, perms.tolist()))
    y_all = np.full((perms.shape[0], 13), top)
    y_all[np.arange(perms.shape[0])[:, None], perms] = lows
    w_all = _oracle_w(y_all, s)
    rho_all = _oracle_rho(y_all, s)
    w_obs = float(_oracle_w(_OUTCOME[None, :], s)[0])
    rho_obs = float(_oracle_rho(_OUTCOME[None, :], s)[0])
    w_p = np.mean(np.abs(w_all - 0.5) >= abs(w_obs - 0.5) - 1e-12)
    rho_p = np.mean(np.abs(rho_all) >= abs(rho_obs) - 1e-12)

    splits = np.array(list(combinations(range(13), 4)), dtype=np.int64)
    low_mask = np.zeros((splits.shape[0], 13), dtype=bool)
    low_mask[np.arange(splits.shape[0])[:, None], splits] = True
    u_all = _oracle_u(low_mask, s)
    u_obs = float(_oracle_u((_OUTCOME < top)[None, :], s)[0])
    u_p = np.mean(np.abs(u_all / 36 - 0.5) >= abs(u_obs / 36 - 0.5) - 1e-12)

    got = exact_preference(_OUTCOME, s)
    assert abs(got.W - w_obs) <= 1e-12
    assert abs(got.rho - rho_obs) <= 1e-12
    assert got.mann_whitney_u == u_obs
    assert got.W_p_two_sided == pytest.approx(w_p, abs=1e-15)
    assert got.rho_p_two_sided == pytest.approx(rho_p, abs=1e-15)
    assert got.auroc_p_two_sided == pytest.approx(u_p, abs=1e-15)


def test_rejects_wrong_census_and_bad_arrays() -> None:
    score = np.arange(13, dtype=np.float64)
    bad_outcomes = [
        np.array([0, 1, 2, 3] + [4] * 8, dtype=np.float64),
        np.array([0, 1, 2, 3] + [4] * 10, dtype=np.float64),
        np.array([0, 1, 2, 2] + [4] * 9, dtype=np.float64),
        np.array([0, 1, 2] + [4] * 10, dtype=np.float64),
        np.array([0, 1, 2, 3, 3] + [4] * 8, dtype=np.float64),
        np.array([0, 1, 2, np.nan] + [4] * 9),
        cast(FloatArray, _OUTCOME.astype(np.float32)),
    ]
    for outcome in bad_outcomes:
        with pytest.raises(ValueError):
            exact_preference(outcome, score)
    bad_scores = [np.ones(13), np.append(score[:-1], np.inf), score[:-1], cast(FloatArray, score.astype(np.float32))]
    for bad in bad_scores:
        with pytest.raises(ValueError):
            exact_preference(_OUTCOME, bad)


def test_inputs_are_not_mutated() -> None:
    outcome, score = _OUTCOME.copy(), _TIED_SCORE.copy()
    exact_preference(outcome, score)
    assert np.array_equal(outcome, _OUTCOME)
    assert np.array_equal(score, _TIED_SCORE)


def test_windows() -> None:
    assert np.array_equal(window("fwd"), np.arange(46, 57))
    assert np.array_equal(window("rev"), np.arange(19, 0, -1))
    assert np.array_equal(window("fwd", 8, 53), np.arange(46, 54))
    assert np.array_equal(window("rev", 8, 53), np.arange(19, 7, -1))
    assert np.array_equal(window("fwd", blind=True), np.arange(26, 45))
    assert np.array_equal(window("rev", blind=True), np.arange(44, 25, -1))
    assert np.array_equal(window("fwd", 8, 53, blind=True), np.arange(26, 45))
    assert np.array_equal(window("rev", 8, 53, blind=True), np.arange(44, 25, -1))
    assert window("fwd").dtype == np.int64
    assert window("rev", blind=True).dtype == np.int64


def test_window_rejects_malformed_ranges() -> None:
    for first, last in ((0, 56), (20, 56), (1, 45), (1, 57), (-1, 50)):
        for blind in (False, True):
            with pytest.raises(ValueError):
                window("fwd", first, last, blind=blind)
            with pytest.raises(ValueError):
                window("rev", first, last, blind=blind)
    with pytest.raises(ValueError):
        window(cast(Direction, "up"))


def test_pooled_scores_multiple_parents_ignore_anchors() -> None:
    raw = np.array([-1.5, -2.0, -0.5, -7.0, -6.0, -8.5])
    parents = np.array([4, 4, 4, 9, 9, 9], dtype=np.int64)
    base = pooled_scores(raw, np.array([-5.0, -5.0, -5.0, -9.0, -9.0, -9.0]), parents)
    other = pooled_scores(raw, np.array([1.0, 1.0, 1.0, -30.0, -30.0, -30.0]), parents)
    assert np.array_equal(base, raw)
    assert np.array_equal(base, other)
    assert base is not raw


def test_pooled_scores_single_parent_subtracts_anchor() -> None:
    raw = np.array([-1.5, -2.0, -0.5])
    got = pooled_scores(raw, np.full(3, -5.0), np.full(3, 7, dtype=np.int64))
    assert np.array_equal(got, np.array([3.5, 3.0, 4.5]))
    shifted = pooled_scores(raw, np.full(3, 2.0), np.full(3, 7, dtype=np.int64))
    assert np.array_equal(shifted, raw - 2.0)


def test_pooled_scores_rejects_invalid_input() -> None:
    raw = np.array([-1.0, -2.0, -3.0])
    parents = np.array([1, 1, 2], dtype=np.int64)
    anchor = np.array([-5.0, -5.0, -6.0])
    with pytest.raises(ValueError):
        pooled_scores(raw, np.array([-5.0, -5.5, -6.0]), parents)
    with pytest.raises(ValueError):
        pooled_scores(raw, anchor[:2], parents)
    with pytest.raises(ValueError):
        pooled_scores(np.array([-1.0, np.nan, -3.0]), anchor, parents)
    with pytest.raises(ValueError):
        pooled_scores(raw, np.array([-5.0, -5.0, np.inf]), parents)
    with pytest.raises(ValueError):
        pooled_scores(raw, anchor, parents.astype(np.float64))
    with pytest.raises(ValueError):
        pooled_scores(raw[:0], anchor[:0], parents[:0])
