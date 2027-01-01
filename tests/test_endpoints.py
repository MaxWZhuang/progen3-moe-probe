"""Known-answer tests for the precision endpoint family against scalar oracles."""

import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from typing import cast

import numpy as np
import pytest

from progen3_moe.analysis.endpoints import PRECISION_ARMS, PrecisionEndpoint, precision_endpoints
from progen3_moe.types import FloatArray, IntArray

_Key = tuple[str | None, str]
_Found = dict[tuple[str | None, str, int], PrecisionEndpoint]
_Summary = tuple[float, float, float, float, int, int]

_ARMS = ("A_32", "C_ctx32", "D_16", "C_ctx16", "E_fix", "C_num", "B_num", "D_16_dyn")
_FIVE = ("D_16", "E_fix", "C_num", "B_num", "D_16_dyn")
_ASSAYS = ("AbundancePCA", "RAF1 BindingPCA", "MoCHI -ddG_f", "RAF1 -ddG_b")
_SEED = 20260414
_SITES = ((7, 10, 1, 3), (2, 11, 0, 5), (11, 12, 0, 2), (5, 9, 2, 4))
_COEF = (2, 5, 4, 7, 1, 8, 3, 6)
_LOCAL: tuple[_Key, ...] = (
    *((None, m) for m in ("U32", "U16", "delta_U", "delta_delta_rho_within")),
    *((a, m) for a in _FIVE for m in ("delta_W_within", "delta_rho_within")),
)
_WIDE: tuple[_Key, ...] = (
    (None, "delta_U"),
    (None, "delta_delta_rho_within"),
    ("D_16", "delta_W_within"),
    ("D_16", "delta_rho_within"),
    ("D_16_dyn", "delta_W_within"),
    ("D_16_dyn", "delta_rho_within"),
)


def _arrays() -> tuple[IntArray, FloatArray, dict[str, FloatArray]]:
    """Sites 7, 2 and 11 are eligible, site 5 has 9 finite outcomes, and D_16_dyn is constant on site 7."""
    rows: list[tuple[int, float, list[float]]] = []
    for position, n_finite, n_missing, shift in _SITES:
        for k in range(n_finite + n_missing):
            outcome = float((3 * k + shift) % 7) if k < n_finite else math.nan
            row = [float((c * k + j + shift) % 9) for j, c in enumerate(_COEF)]
            if position == 7:
                row[7] = 4.0
            rows.append((position, outcome, row))
    rows = rows[::3] + rows[1::3] + rows[2::3]
    positions = np.array([r[0] for r in rows], dtype=np.int64)
    outcomes = np.array([r[1] for r in rows], dtype=np.float64)
    scores = {a: np.array([r[2][j] for r in rows], dtype=np.float64) for j, a in enumerate(_ARMS)}
    return positions, outcomes, scores


def _total(values: list[float]) -> float:
    total = 0.0
    for v in values:
        total += v
    return total


def _draws(n_sites: int, n_boot: int) -> list[list[int]]:
    rng = random.Random(_SEED)
    return [[rng.randrange(n_sites) for _ in range(n_sites)] for _ in range(n_boot)]


def _mean_valid(values: list[float], draw: list[int]) -> float:
    picked = [values[i] for i in draw if not math.isnan(values[i])]
    return _total(picked) / len(picked) if picked else math.nan


def _quantile(ordered: list[float], p: float) -> float:
    h = (len(ordered) - 1) * p
    k = math.floor(h)
    a, b = ordered[k], ordered[min(k + 1, len(ordered) - 1)]
    return a + (b - a) * (h - k)


def _summary(point: float, reps: list[float]) -> _Summary:
    valid = sorted(r for r in reps if not math.isnan(r))
    average = _total(valid) / len(valid)
    spread = 0.0
    for d in valid:
        spread += (d - average) ** 2
    se = math.sqrt(spread / (len(valid) - 1))
    return point, se, _quantile(valid, 0.025), _quantile(valid, 0.975), len(valid), len(reps) - len(valid)


def _expect(values: list[float], n_boot: int) -> _Summary:
    point = _mean_valid(values, list(range(len(values))))
    return _summary(point, [_mean_valid(values, d) for d in _draws(len(values), n_boot)])


def _finite_sites(pos: IntArray, y: FloatArray) -> dict[int, list[int]]:
    sites: dict[int, list[int]] = {}
    for i, (site, outcome) in enumerate(zip(pos.tolist(), y.tolist(), strict=True)):
        if not math.isnan(outcome):
            sites.setdefault(site, []).append(i)
    return dict(sorted(sites.items()))


def _w(y: list[float], s: list[float]) -> float:
    credit, pairs = 0.0, 0
    for i in range(len(y)):
        for j in range(i + 1, len(y)):
            if y[i] != y[j]:
                pairs += 1
                product = (s[i] - s[j]) * (y[i] - y[j])
                credit += 1.0 if product > 0 else 0.5 if product == 0 else 0.0
    return credit / pairs if pairs else math.nan


def _ranks2(x: list[float]) -> list[int]:
    ordered = sorted(x)
    return [bisect_left(ordered, v) + bisect_right(ordered, v) + 1 for v in x]


def _rho(y: list[float], s: list[float]) -> float:
    """Pearson correlation of twice-midranks centered by n + 1, using exact integer sums."""
    centre = len(y) + 1
    a = [r - centre for r in _ranks2(y)]
    b = [r - centre for r in _ranks2(s)]
    cross = sum(p * q for p, q in zip(a, b, strict=True))
    sumxx = sum(p * p for p in a)
    sumyy = sum(q * q for q in b)
    return math.nan if sumxx == 0 or sumyy == 0 else cross / math.sqrt(sumxx * sumyy)


def _diff(a: list[float], b: list[float]) -> list[float]:
    return [p - q for p, q in zip(a, b, strict=True)]


def _local_table(pos: IntArray, y: FloatArray, scores: Mapping[str, FloatArray]) -> dict[_Key, list[float]]:
    yl = y.tolist()
    sl = {a: scores[a].tolist() for a in _ARMS}
    w: dict[str, list[float]] = {a: [] for a in _ARMS}
    r: dict[str, list[float]] = {a: [] for a in _ARMS}
    for rows in _finite_sites(pos, y).values():
        if len(rows) >= 10:
            target = [yl[i] for i in rows]
            for a in _ARMS:
                column = [sl[a][i] for i in rows]
                w[a].append(_w(target, column))
                r[a].append(_rho(target, column))
    u32 = _diff(w["A_32"], w["C_ctx32"])
    u16 = _diff(w["D_16"], w["C_ctx16"])
    table: dict[_Key, list[float]] = {
        (None, "U32"): u32,
        (None, "U16"): u16,
        (None, "delta_U"): _diff(u16, u32),
        (None, "delta_delta_rho_within"): _diff(
            _diff(r["D_16"], r["C_ctx16"]), _diff(r["A_32"], r["C_ctx32"])
        ),
    }
    for a in _FIVE:
        table[(a, "delta_W_within")] = _diff(w[a], w["A_32"])
        table[(a, "delta_rho_within")] = _diff(r[a], r["A_32"])
    return table


def _by_key(result: tuple[PrecisionEndpoint, ...]) -> _Found:
    return {(e.arm, e.measure, e.interval.n_boot): e for e in result}


def _check(entry: PrecisionEndpoint, want: _Summary) -> None:
    iv = entry.interval
    for got, expected in zip((iv.estimate, iv.se, iv.ci_low, iv.ci_high), want[:4], strict=True):
        assert float(got).hex() == expected.hex()
    assert (iv.n_valid_draws, iv.n_degenerate_draws) == want[4:]


def test_arm_vocabulary_is_fixed() -> None:
    assert PRECISION_ARMS == _ARMS


def test_abundance_entries_have_expected_keys_and_counts() -> None:
    pos, y, scores = _arrays()
    result = precision_endpoints(pos, y, scores, assay="AbundancePCA")
    found = _by_key(result)
    want = {(a, m, 1000) for a, m in _LOCAL} | {(a, m, 5000) for a, m in _WIDE}
    want |= {(a, "delta_rho_global", 1000) for a in _FIVE}
    assert len(result) == len(found) == len(want) == 25
    assert set(found) == want
    for (_, measure, n_boot), entry in found.items():
        is_global = measure == "delta_rho_global"
        assert entry.assay == "AbundancePCA"
        assert (entry.n_assayed, entry.n_eligible) == (42, 42 if is_global else 33)
        assert entry.interval.n_units == (4 if is_global else 3)
        assert entry.interval.n_boot == n_boot


def test_local_intervals_match_scalar_oracle() -> None:
    pos, y, scores = _arrays()
    found = _by_key(precision_endpoints(pos, y, scores, assay="AbundancePCA"))
    for (arm, measure), values in _local_table(pos, y, scores).items():
        for n_boot in (1000, 5000) if (arm, measure) in _WIDE else (1000,):
            _check(found[(arm, measure, n_boot)], _expect(values, n_boot))


def test_undefined_site_gives_degenerate_draws_and_prefix_replay() -> None:
    pos, y, scores = _arrays()
    found = _by_key(precision_endpoints(pos, y, scores, assay="AbundancePCA"))
    values = _local_table(pos, y, scores)[("D_16_dyn", "delta_rho_within")]
    assert [math.isnan(v) for v in values] == [False, True, False]
    draws = _draws(3, 5000)
    assert draws[:1000] == _draws(3, 1000)
    point = _mean_valid(values, [0, 1, 2])
    reps = [_mean_valid(values, d) for d in draws]
    full = found[("D_16_dyn", "delta_rho_within", 5000)]
    prefix = found[("D_16_dyn", "delta_rho_within", 1000)]
    assert full.interval.n_degenerate_draws == sum(d == [1, 1, 1] for d in draws) > 0
    assert prefix.interval.n_degenerate_draws == sum(d == [1, 1, 1] for d in draws[:1000]) > 0
    assert full.interval.n_valid_draws + full.interval.n_degenerate_draws == 5000
    _check(full, _summary(point, reps))
    _check(prefix, _summary(point, reps[:1000]))


@pytest.mark.parametrize("arm", _FIVE)
def test_global_contrast_resamples_selected_rows(arm: str) -> None:
    pos, y, scores = _arrays()
    found = _by_key(precision_endpoints(pos, y, scores, assay="AbundancePCA"))
    entry = found[(arm, "delta_rho_global", 1000)]
    members = list(_finite_sites(pos, y).values())
    yl, base, other = y.tolist(), scores["A_32"].tolist(), scores[arm].tolist()

    def contrast(rows: list[int]) -> float:
        target = [yl[i] for i in rows]
        return _rho(target, [other[i] for i in rows]) - _rho(target, [base[i] for i in rows])

    point = contrast([i for rows in members for i in rows])
    reps = [contrast([i for k in d for i in members[k]]) for d in _draws(len(members), 1000)]
    _check(entry, _summary(point, reps))
    assert (entry.n_assayed, entry.n_eligible, entry.interval.n_units) == (42, 42, 4)


def test_single_site_closed_form_values() -> None:
    order = [3, 8, 1, 6, 0, 9, 4, 2, 7, 5]
    t = np.arange(10.0)[order]
    scores = {
        "A_32": t,
        "C_ctx32": -t,
        "D_16": t,
        "C_ctx16": t,
        "E_fix": np.floor(t / 2),
        "C_num": t,
        "B_num": -t,
        "D_16_dyn": t,
    }
    pos = np.full(10, 4, dtype=np.int64)
    result = precision_endpoints(pos, t, scores, assay="RAF1 -ddG_b")
    want: dict[_Key, float] = {
        (None, "U32"): 1.0,
        (None, "U16"): 0.0,
        (None, "delta_U"): -1.0,
        (None, "delta_delta_rho_within"): -2.0,
        ("E_fix", "delta_W_within"): 42.5 / 45 - 1.0,
        ("E_fix", "delta_rho_within"): 80.0 / math.sqrt(80.0 * 82.5) - 1.0,
        ("B_num", "delta_W_within"): -1.0,
        ("B_num", "delta_rho_within"): -2.0,
    }
    for arm in ("D_16", "C_num", "D_16_dyn"):
        want[(arm, "delta_W_within")] = 0.0
        want[(arm, "delta_rho_within")] = 0.0
    assert len(result) == len(want) == 14
    for entry in result:
        iv = entry.interval
        expected = want[(entry.arm, entry.measure)]
        _check(entry, _summary(expected, [expected] * 1000))
        assert (entry.n_assayed, entry.n_eligible, iv.n_units) == (10, 10, 1)
        assert (iv.n_valid_draws, iv.n_degenerate_draws) == (1000, 0)


def test_score_key_order_does_not_change_result() -> None:
    pos, y, scores = _arrays()
    reordered = {arm: scores[arm] for arm in reversed(_ARMS)}
    assert precision_endpoints(pos, y, reordered, assay="AbundancePCA") == precision_endpoints(
        pos, y, scores, assay="AbundancePCA"
    )


@pytest.mark.parametrize("assay", _ASSAYS[1:])
def test_other_assays_return_local_entries_only(assay: str) -> None:
    pos, y, scores = _arrays()
    base = _by_key(precision_endpoints(pos, y, scores, assay="AbundancePCA"))
    result = precision_endpoints(pos, y, scores, assay=assay)
    found = _by_key(result)
    assert len(result) == len(found) == 14
    assert set(found) == {(a, m, 1000) for a, m in _LOCAL}
    for key, entry in found.items():
        assert entry.assay == assay
        assert (entry.n_assayed, entry.n_eligible) == (42, 33)
        assert entry.interval == base[key].interval


@pytest.mark.parametrize(
    "case",
    (
        "empty",
        "positions_2d",
        "positions_int32",
        "positions_float",
        "outcomes_float32",
        "outcomes_short",
        "outcomes_inf",
        "missing_arm",
        "extra_arm",
        "score_nan_on_missing_outcome",
        "score_inf",
        "score_short",
        "score_float32",
        "assay",
        "no_eligible_site",
        "all_missing",
    ),
)
def test_invalid_inputs_raise_value_error(case: str) -> None:
    pos, y, scores = _arrays()
    p: object = pos
    v: object = y
    s: dict[str, object] = {**scores}
    assay = "AbundancePCA"
    missing_row = int(np.flatnonzero(np.isnan(y))[0])
    match case:
        case "empty":
            p, v, s = pos[:0], y[:0], {k: x[:0] for k, x in scores.items()}
        case "positions_2d":
            p = pos.reshape(-1, 1)
        case "positions_int32":
            p = pos.astype(np.int32)
        case "positions_float":
            p = pos.astype(np.float64)
        case "outcomes_float32":
            v = y.astype(np.float32)
        case "outcomes_short":
            v = y[:-1]
        case "outcomes_inf":
            v = np.where(np.arange(len(y)) == 0, np.inf, y)
        case "missing_arm":
            del s["E_fix"]
        case "extra_arm":
            s["X_arm"] = scores["A_32"]
        case "score_nan_on_missing_outcome":
            bad = scores["D_16"].copy()
            bad[missing_row] = np.nan
            s["D_16"] = bad
        case "score_inf":
            bad = scores["D_16"].copy()
            bad[0] = np.inf
            s["D_16"] = bad
        case "score_short":
            s["C_num"] = scores["C_num"][:-1]
        case "score_float32":
            s["B_num"] = scores["B_num"].astype(np.float32)
        case "assay":
            assay = "Unknown assay"
        case "no_eligible_site":
            p = np.arange(len(pos), dtype=np.int64)
        case "all_missing":
            v = np.full(len(y), np.nan)
        case _:
            raise AssertionError(case)
    with pytest.raises(ValueError):
        precision_endpoints(
            cast(IntArray, p), cast(FloatArray, v), cast(Mapping[str, FloatArray], s), assay=assay
        )
