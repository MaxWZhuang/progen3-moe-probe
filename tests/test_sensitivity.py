"""Known-answer tests for rank-shift and AUROC summaries against scalar oracles."""

import math
from dataclasses import FrozenInstanceError, fields

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.sensitivity import (
    RankShift,
    StratifiedAUC,
    TokenAUC,
    rank_shift,
    stratified_auc,
    token_auc,
)
from progen3_moe.types import FloatArray, IntArray

POS = np.array([7, 3, 5, 3, 9, 7, 3, 5, 3], dtype=np.int64)
Y = np.array([9.0, 1.0, 5.0, 2.0, 6.0, 10.0, 0.0, 4.0, 3.0])
REF = np.array([1.0, 1.5, 1.0, 2.5, 2.0, 2.0, 0.5, 0.0, 3.5])
SCORE = np.array([8.0, 1.0, 4.0, 0.5, 5.0, 7.0, 1.5, 4.5, 0.0])

S_POS = np.array([6, 2, 1, 6, 9, 6, 1, 2, 6, 6], dtype=np.int64)
S_LAB = np.array([c == "P" for c in "NNPPPNNNPN"], dtype=np.bool_)
S_SCORE = np.array([0.6, 0.95, 0.9, 0.5, 0.1, 0.2, 0.4, 0.85, 0.3, 0.5])

T_LAB = np.array([c == "P" for c in "NPPNPNNPNPNPN"], dtype=np.bool_)
T_SCORE = np.array([2.0, 0.0, 1.5, 0.0, 3.0, 0.5, 1.5, 0.0, 2.0, 1.5, 0.0, 2.0, 0.0])


def _centered_ranks(v: list[float]) -> list[int]:
    return [2 * sum(w < x for w in v) + sum(w == x for w in v) - len(v) for x in v]


def _rho(x: list[float], y: list[float]) -> float:
    cx, cy = _centered_ranks(x), _centered_ranks(y)
    xx, yy = sum(a * a for a in cx), sum(b * b for b in cy)
    if xx == 0 or yy == 0:
        return math.nan
    return sum(a * b for a, b in zip(cx, cy, strict=True)) / math.sqrt(xx * yy)


def _gap(s: list[float], r: list[float], t: list[float]) -> float:
    return _rho(s, t) - _rho(r, t)


def _mean(pos: list[int], v: list[float], g: int) -> float:
    members = [x for p, x in zip(pos, v, strict=True) if p == g]
    return sum(members) / len(members)


def _shift_oracle(pos: list[int], y: list[float], ref: list[float], sc: list[float], m: int) -> RankShift:
    kept = sorted({p for p in pos if pos.count(p) >= m})
    rows = [i for i, p in enumerate(pos) if p in kept]
    p = [pos[i] for i in rows]
    s, r, t = ([v[i] for i in rows] for v in (sc, ref, y))
    means = [[_mean(p, v, g) for g in kept] for v in (s, r, t)]
    resid = [[x - _mean(p, v, g) for x, g in zip(v, p, strict=True)] for v in (s, r, t)]
    return RankShift(
        n=len(rows),
        sites=len(kept),
        global_rho=_gap(s, r, t),
        means_rho=_gap(*means),
        pooled_centered_rho=_gap(*resid),
    )


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def _run(
    positions: IntArray, y: FloatArray, ref: FloatArray, scores: FloatArray, m: int
) -> tuple[RankShift, RankShift]:
    got = rank_shift(positions, y, ref, scores, min_size=m)
    want = _shift_oracle(positions.tolist(), y.tolist(), ref.tolist(), scores.tolist(), m)
    return got, want


def _credit(pos_s: list[float], neg_s: list[float]) -> int:
    return sum(2 * (p > n) + (p == n) for p in pos_s for n in neg_s)


def _auc(pos_s: list[float], neg_s: list[float]) -> float:
    return _credit(pos_s, neg_s) / (2 * len(pos_s) * len(neg_s))


def _stratified_oracle(pos: list[int], lab: list[bool], sc: list[float]) -> StratifiedAUC:
    def split(rows: list[int]) -> tuple[list[float], list[float]]:
        return [sc[i] for i in rows if lab[i]], [sc[i] for i in rows if not lab[i]]

    groups = [[i for i, p in enumerate(pos) if p == g] for g in sorted(set(pos))]
    mixed = [rows for rows in groups if 0 < sum(lab[i] for i in rows) < len(rows)]
    parts = [split(rows) for rows in mixed]
    matched = [i for rows in mixed for i in rows]
    pairs = sum(len(a) * len(b) for a, b in parts)
    return StratifiedAUC(
        sites=len(mixed),
        n_matched=len(matched),
        pairs=pairs,
        overall=_auc(*split(list(range(len(pos))))),
        matched=_auc(*split(matched)),
        pair_pooled=sum(_credit(a, b) for a, b in parts) / (2 * pairs),
        site_equal=sum(_auc(a, b) for a, b in parts) / len(parts),
    )


def test_rank_shift_contrasts_are_distinct_and_match_oracle() -> None:
    got, want = _run(POS, Y, REF, SCORE, 2)
    assert (got.n, got.sites) == (8, 3)
    assert _same(got.global_rho, want.global_rho)
    assert _same(got.means_rho, want.means_rho)
    assert _same(got.pooled_centered_rho, want.pooled_centered_rho)
    assert got.means_rho == 1.5
    assert got.global_rho > 0 > got.pooled_centered_rho
    assert len({got.global_rho, got.means_rho, got.pooled_centered_rho}) == 3


def test_rank_shift_min_size_filters_positions() -> None:
    kept, _ = _run(POS, Y, REF, SCORE, 1)
    assert (kept.n, kept.sites) == (9, 4)
    got, want = _run(POS, Y, REF, SCORE, 3)
    assert (got.n, got.sites) == (want.n, want.sites) == (4, 1)
    assert _same(got.global_rho, want.global_rho)


def test_rank_shift_constant_outcome_is_undefined_everywhere() -> None:
    got, _ = _run(POS, np.zeros(9), REF, SCORE, 1)
    assert math.isnan(got.global_rho)
    assert math.isnan(got.means_rho)
    assert math.isnan(got.pooled_centered_rho)


def test_rank_shift_position_constant_scores_leave_only_centered_undefined() -> None:
    got, want = _run(POS, Y, REF, (POS // 2).astype(np.float64), 2)
    assert math.isnan(got.pooled_centered_rho) and math.isnan(want.pooled_centered_rho)
    assert not math.isnan(got.global_rho) and _same(got.global_rho, want.global_rho)
    assert not math.isnan(got.means_rho) and _same(got.means_rho, want.means_rho)


_REPEATS = (10, 11, 17)


def _unequal_positions() -> IntArray:
    return np.repeat(np.array([2, 3, 4], dtype=np.int64), _REPEATS)


def _scramble(n: int, step: int) -> FloatArray:
    return ((np.arange(n) * step) % n).astype(np.float64)


def _orders(n: int) -> tuple[IntArray, IntArray]:
    return np.arange(n, dtype=np.int64), np.random.default_rng(11).permutation(n).astype(np.int64)


def _partial_column(centre: float, delta: FloatArray) -> tuple[FloatArray, FloatArray]:
    values = np.concatenate([np.full(21, 0.9), centre + delta])
    return values, np.concatenate([np.zeros(21), delta])


def test_rank_shift_constant_nondyadic_outcome_with_unequal_repeats_is_undefined() -> None:
    pos = np.concatenate([_unequal_positions(), np.full(3, 9, dtype=np.int64)])
    n = pos.size
    ref = _scramble(n, 3) * 0.25
    score = -1.0 - _scramble(n, 7) * 0.125
    y = np.full(n, 0.9)
    for o in _orders(n):
        got = rank_shift(pos[o], y[o], ref[o], score[o], min_size=10)
        assert (got.n, got.sites) == (38, 3)
        assert math.isnan(got.global_rho)
        assert math.isnan(got.means_rho)
        assert math.isnan(got.pooled_centered_rho)


@pytest.mark.parametrize("constant_role", ["reference", "scores"])
def test_rank_shift_nondyadic_position_constant_role_leaves_pooled_undefined(constant_role: str) -> None:
    pos = _unequal_positions()
    n = pos.size
    y = _scramble(n, 3) * 0.5
    constant, varying = 0.1 * pos.astype(np.float64), _scramble(n, 5) * 0.25
    ref, score = (constant, varying) if constant_role == "reference" else (varying, constant)
    for o in _orders(n):
        got = rank_shift(pos[o], y[o], ref[o], score[o], min_size=10)
        assert math.isnan(got.pooled_centered_rho)
        assert not math.isnan(got.global_rho)


def test_rank_shift_partially_constant_groups_match_scalar_oracle_with_exact_zero_residuals() -> None:
    pos = _unequal_positions()
    d_y = np.array([-2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2], dtype=np.float64) * 0.25
    d_ref = (_scramble(17, 5) - 8) * 0.125
    d_score = (np.arange(17, dtype=np.float64) - 8) * 0.125
    y, y_res = _partial_column(0.5, d_y)
    ref, ref_res = _partial_column(0.5, d_ref)
    score, score_res = _partial_column(1.5, d_score)
    want_means = _gap([0.9, 0.9, 1.5], [0.9, 0.9, 0.5], [0.9, 0.9, 0.5])
    for o in _orders(pos.size):
        got = rank_shift(pos[o], y[o], ref[o], score[o], min_size=10)
        want_global = _gap(score[o].tolist(), ref[o].tolist(), y[o].tolist())
        want_pooled = _gap(score_res[o].tolist(), ref_res[o].tolist(), y_res[o].tolist())
        assert not math.isnan(got.pooled_centered_rho)
        assert _same(got.global_rho, want_global)
        assert _same(got.means_rho, want_means)
        assert _same(got.pooled_centered_rho, want_pooled)


def test_tied_means_of_unequal_nonconstant_groups() -> None:
    """Every site mean of y is exactly 1/2, so the means contrast is undefined and residuals decide."""
    pos = _unequal_positions()
    y = np.concatenate([[0.4] * (n // 2) + [0.6] * (n // 2) + [0.5] * (n % 2) for n in _REPEATS])
    ref = np.arange(pos.size, dtype=np.float64)
    res = ref - np.repeat([4.5, 15.0, 29.0], _REPEATS)
    reverse = np.arange(pos.size, dtype=np.int64)[::-1]
    for o in (*_orders(pos.size), reverse):
        got = rank_shift(pos[o], y[o], ref[o], -ref[o], min_size=10)
        want = _gap((-res[o]).tolist(), res[o].tolist(), (y[o] - 0.5).tolist())
        assert math.isnan(got.means_rho)
        assert _same(got.pooled_centered_rho, want)


def test_stratified_auc_estimands_differ_and_match_enumeration() -> None:
    got = stratified_auc(S_POS, S_LAB, S_SCORE)
    assert got == _stratified_oracle(S_POS.tolist(), S_LAB.tolist(), S_SCORE.tolist())
    assert got == StratifiedAUC(
        sites=2,
        n_matched=7,
        pairs=7,
        overall=17 / 48,
        matched=0.625,
        pair_pooled=0.5,
        site_equal=(1.0 + 5 / 12) / 2,
    )
    assert len({got.overall, got.matched, got.pair_pooled, got.site_equal}) == 4


def test_mixed_support_does_not_depend_on_class_order() -> None:
    """Inverting labels and permuting rows keeps sites 1 and 6 mixed, with sites 2 and 9 one-class."""
    order = np.array([4, 9, 2, 7, 0, 5, 8, 1, 6, 3], dtype=np.int64)
    pos = S_POS[order]
    lab = ~S_LAB[order]
    score = S_SCORE[order]
    assert pos[0] == pos.max() and not lab[0]
    assert int(np.sum(pos == pos.max())) == 1
    got = stratified_auc(pos, lab, score)
    assert got == _stratified_oracle(pos.tolist(), lab.tolist(), score.tolist())
    assert (got.sites, got.n_matched, got.pairs) == (2, 7, 7)


def test_token_auc_counts_tied_levels_and_zeros() -> None:
    pos, neg = T_SCORE[T_LAB].tolist(), T_SCORE[~T_LAB].tolist()
    got = token_auc(T_LAB, T_SCORE)
    assert got == TokenAUC(n=13, positive=6, levels=5, zeros=5, ties=10, pairs=42, auroc=_auc(pos, neg))
    assert 0.0 < got.auroc < 1.0


@pytest.mark.parametrize("value", [0.0, 0.25])
def test_token_auc_constant_feature_reports_half_without_discrimination(value: float) -> None:
    labels = np.array([True, False, False, True, False], dtype=np.bool_)
    got = token_auc(labels, np.full(5, value))
    zeros = 5 if value == 0.0 else 0
    assert got == TokenAUC(n=5, positive=2, levels=1, zeros=zeros, ties=6, pairs=6, auroc=0.5)


def test_results_are_frozen_and_slotted() -> None:
    results = (
        rank_shift(POS, Y, REF, SCORE, min_size=2),
        stratified_auc(S_POS, S_LAB, S_SCORE),
        token_auc(T_LAB, T_SCORE),
    )
    for result in results:
        assert not hasattr(result, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(result, fields(result)[0].name, 0)


P4 = np.array([1, 1, 2, 2], dtype=np.int64)
V4 = np.array([0.0, 1.0, 2.0, 3.0])
L4 = np.array([True, False, True, False], dtype=np.bool_)
NAN4 = np.array([0.0, np.nan, 1.0, 2.0])
INF4 = np.array([0.0, np.inf, 1.0, 2.0])


@pytest.mark.parametrize(
    ("positions", "y", "reference", "scores", "min_size"),
    [
        (P4[:0], V4[:0], V4[:0], V4[:0], 1),
        (P4[:3], V4, V4, V4, 1),
        (P4, V4, V4[:3], V4, 1),
        (P4.astype(np.int32), V4, V4, V4, 1),
        (P4, V4.astype(np.float32), V4, V4, 1),
        (P4, V4, V4, NAN4, 1),
        (P4, V4, INF4, V4, 1),
        (P4.reshape(2, 2), V4.reshape(2, 2), V4.reshape(2, 2), V4.reshape(2, 2), 1),
        (P4, V4, V4, V4, 0),
        (P4, V4, V4, V4, -1),
        (P4, V4, V4, V4, 3),
    ],
)
def test_rank_shift_rejects_malformed(
    positions: IntArray, y: FloatArray, reference: FloatArray, scores: FloatArray, min_size: int
) -> None:
    with pytest.raises(ValueError):
        rank_shift(positions, y, reference, scores, min_size=min_size)


def test_only_singletons_have_no_matched_pairs() -> None:
    """Distinct positions give one row per site, so no within-site positive-negative pair exists."""
    positions = np.arange(4, dtype=np.int64)
    positive = np.array([True, False, True, False], dtype=np.bool_)
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError):
        stratified_auc(positions, positive, scores)


@pytest.mark.parametrize(
    ("positions", "positive", "scores"),
    [
        (P4[:0], L4[:0], V4[:0]),
        (P4, L4[:3], V4),
        (P4.astype(np.int32), L4, V4),
        (P4, L4.astype(np.int64), V4),
        (P4, L4, V4.astype(np.float32)),
        (P4, L4, NAN4),
        (P4, L4, INF4),
        (P4.reshape(2, 2), L4.reshape(2, 2), V4.reshape(2, 2)),
        (P4, np.array([True, True, False, False], dtype=np.bool_), V4),
    ],
)
def test_stratified_auc_rejects_malformed(
    positions: IntArray, positive: NDArray[np.bool_], scores: FloatArray
) -> None:
    with pytest.raises(ValueError):
        stratified_auc(positions, positive, scores)


@pytest.mark.parametrize(
    ("positive", "scores"),
    [
        (L4[:0], V4[:0]),
        (L4[:3], V4),
        (L4.astype(np.int64), V4),
        (L4, V4.astype(np.float32)),
        (L4, NAN4),
        (L4, INF4),
        (L4.reshape(2, 2), V4.reshape(2, 2)),
        (np.ones(4, dtype=np.bool_), V4),
        (np.zeros(4, dtype=np.bool_), V4),
    ],
)
def test_token_auc_rejects_malformed(positive: NDArray[np.bool_], scores: FloatArray) -> None:
    with pytest.raises(ValueError):
        token_auc(positive, scores)
