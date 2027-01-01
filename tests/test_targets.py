"""Known-answer tests for target decomposition means, route support and event discrimination."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.sensitivity import TokenAUC
from progen3_moe.analysis.targets import (
    TARGET_ARMS,
    TERMS,
    EventAUC,
    RouteSupport,
    TargetMeans,
    event_aucs,
    route_support,
    target_means,
)
from progen3_moe.types import FloatArray, IntArray

BoolArray = NDArray[np.bool_]
Margins = NDArray[np.float32]
Cell = tuple[int, int, int, int]

FORMS = ("full_raw", "full_WT", "full_centered", "post_raw", "post_WT", "post_centered", "prefix_raw")
SLOTS = np.array([[2, 189], [100, 91], [188, 3]], dtype=np.int64)
FOUR_SLOTS = np.array([[3, 188], [188, 3], [100, 91], [91, 100]], dtype=np.int64)


def test_vocabulary() -> None:
    assert TARGET_ARMS == ("A_32", "B_num", "C_num", "D_16", "E_fix")
    assert len(TERMS) == 8
    assert TERMS[0] == "excess_total"
    assert TERMS[-1] == "t3_fixed_route_bf16_noise"


@dataclass(frozen=True)
class Panel:
    ll: FloatArray
    wt: FloatArray
    slots: IntArray
    raw: FloatArray
    reference: FloatArray
    centered: FloatArray

    def run(self) -> TargetMeans:
        return target_means(self.ll, self.wt, self.slots, self.raw, self.reference, self.centered)


def panel(ll: FloatArray, wt: FloatArray, slots: IntArray) -> Panel:
    raw = np.ascontiguousarray(ll.sum(axis=3).mean(axis=2).T)
    reference = wt.sum(axis=2).mean(axis=1)
    return Panel(ll, wt, slots, raw, reference, raw - reference)


def dyadic_panel() -> Panel:
    arm = np.arange(5).reshape(5, 1, 1, 1)
    row = np.arange(3).reshape(1, 3, 1, 1)
    way = np.arange(2).reshape(1, 1, 2, 1)
    tgt = np.arange(191).reshape(1, 1, 1, 191)
    wt = ((arm * 3 + way * 5 + tgt * 7) % 13 - 4) / 8.0
    delta = ((arm * 2 + row * 3 + way + tgt * 5) % 11 - 5) / 16.0
    live = tgt >= SLOTS.reshape(1, 3, 2, 1) - 1
    ll: FloatArray = wt + np.where(live, delta, 0.0)
    return panel(ll, wt[:, 0], SLOTS)


def shifted(a: FloatArray, index: tuple[int, ...], by: float) -> FloatArray:
    out = a.copy()
    out[index] += by
    return out


def terms(v: list[float]) -> list[float]:
    a, b, c, d, e = v
    return [a - d, a - c, c - d, a - b, (c - d) - (a - b), d - e, e - c, c - a]


def mean_terms(rows: list[list[float]]) -> FloatArray:
    cols = [terms(r) for r in rows]
    return np.array([math.fsum(c[k] for c in cols) / len(rows) for k in range(8)], dtype=np.float64)


def directional(p: Panel, i: int, a: int, pick: Callable[[int, int, int, int], float], post: bool) -> float:
    total = 0.0
    for d in range(2):
        start = int(p.slots[i, d]) - 1 if post else 0
        total += math.fsum(pick(a, i, d, t) for t in range(start, 191))
    return total / 2


def enumerated(p: Panel) -> tuple[FloatArray, ...]:
    def ll(a: int, i: int, d: int, t: int) -> float:
        return float(p.ll[a, i, d, t])

    def wt(a: int, i: int, d: int, t: int) -> float:
        return float(p.wt[a, d, t])

    def gap(a: int, i: int, d: int, t: int) -> float:
        return ll(a, i, d, t) - wt(a, i, d, t)

    n = p.ll.shape[1]

    def rows(pick: Callable[[int, int, int, int], float], post: bool) -> list[list[float]]:
        return [[directional(p, i, a, pick, post) for a in range(5)] for i in range(n)]

    full, post_raw = rows(ll, False), rows(ll, True)
    ref = [directional(p, 0, a, wt, False) for a in range(5)]
    centered = [[x - r for x, r in zip(f, ref, strict=True)] for f in full]
    prefix = [[x - y for x, y in zip(f, q, strict=True)] for f, q in zip(full, post_raw, strict=True)]
    forms = (full, [ref] * n, centered, post_raw, rows(wt, True), rows(gap, True), prefix)
    return tuple(mean_terms(f) for f in forms)


def assert_forms(got: TargetMeans, want: tuple[FloatArray, ...]) -> None:
    for name, w in zip(FORMS, want, strict=True):
        form: FloatArray = getattr(got, name)
        assert form.dtype == np.float64, name
        assert form.shape == (8,), name
        assert np.array_equal(form, w), name


def test_target_means_match_enumeration() -> None:
    p = dyadic_panel()
    assert np.any(p.wt[:, :, :1] != 0.0)
    assert np.any(p.ll != p.wt[:, None])
    assert_forms(p.run(), enumerated(p))


def test_target_means_closed_form() -> None:
    c = 2.0 ** np.arange(5)
    live = np.arange(191).reshape(1, 1, 191) >= SLOTS.reshape(3, 2, 1) - 1
    ll: FloatArray = c.reshape(5, 1, 1, 1) * live[None]
    got = panel(ll, np.zeros((5, 2, 191)), SLOTS).run()
    full = 96.5 * np.array([-7.0, -3.0, -4.0, -1.0, -3.0, -8.0, 12.0, 3.0])
    zero = np.zeros(8)
    assert_forms(got, (full, zero, full, full, zero, full, zero))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda p: replace(p, centered=shifted(p.centered, (1, 2), 0.5)), id="centered"),
        pytest.param(lambda p: replace(p, reference=shifted(p.reference, (0,), 0.25)), id="reference"),
        pytest.param(lambda p: replace(p, raw=shifted(p.raw, (2, 4), 0.125)), id="raw"),
        pytest.param(lambda p: panel(shifted(p.ll, (0, 0, 0, 0), 0.125), p.wt, p.slots), id="prefix"),
        pytest.param(lambda p: replace(p, ll=shifted(p.ll, (0, 0, 0, 150), np.nan)), id="nonfinite"),
        pytest.param(lambda p: replace(p, ll=p.ll[:, :, :, :190]), id="shape"),
        pytest.param(lambda p: replace(p, ll=p.ll.astype(np.float32)), id="dtype"),
        pytest.param(lambda p: replace(p, slots=p.slots.astype(np.int32)), id="slot_dtype"),
        pytest.param(
            lambda p: replace(p, slots=np.array([[3, 189], [100, 91], [188, 3]], dtype=np.int64)),
            id="slot_sum",
        ),
        pytest.param(
            lambda p: replace(p, slots=np.array([[1, 190], [100, 91], [188, 3]], dtype=np.int64)),
            id="slot_range",
        ),
    ],
)
def test_target_means_rejects_inconsistent_inputs(change: Callable[[Panel], Panel]) -> None:
    with pytest.raises(ValueError):
        change(dyadic_panel()).run()


FLIPPED: tuple[Cell, ...] = (
    (0, 0, 0, 1), (0, 0, 1, 2), (0, 0, 0, 5), (0, 0, 1, 5), (0, 0, 2, 7), (0, 0, 1, 190),
    (0, 1, 0, 191),
    (1, 1, 0, 3), (1, 1, 1, 4), (1, 1, 2, 4),
    (2, 0, 2, 100), (2, 0, 0, 150), (2, 1, 0, 91), (2, 1, 2, 190),
    (3, 0, 0, 95), (3, 0, 2, 95), (3, 1, 1, 120),
)  # fmt: skip


def toy_flips() -> BoolArray:
    flips = np.zeros((4, 2, 3, 192), dtype=np.bool_)
    for cell in FLIPPED:
        flips[cell] = True
    return flips


def route_oracle(flips: BoolArray, slots: IntArray) -> RouteSupport:
    targets = clean = post = changed = fully = 0
    for i, d in product(range(len(slots)), range(2)):
        s = int(slots[i, d])
        hit = [bool(flips[i, d, :, j].any()) for j in range(192)]
        targets += 191 - s
        clean += sum(not any(hit[: t + 1]) for t in range(s, 191))
        post += int(flips[i, d, :, s:191].sum())
        changed += any(hit[:s])
        fully += not any(hit)
    return RouteSupport(targets, clean, int(flips.sum()), post, changed, fully)


def test_route_support_mixed_flips() -> None:
    flips = toy_flips()
    got = route_support(flips, FOUR_SLOTS)
    assert got == route_oracle(flips, FOUR_SLOTS)
    assert got == RouteSupport(764, 30, 17, 14, 1, 1)


def test_route_support_extremes() -> None:
    none = np.zeros((4, 2, 3, 192), dtype=np.bool_)
    first = none.copy()
    first[:, :, 0, 0] = True
    eos = none.copy()
    eos[:, :, 1, 191] = True
    assert route_support(none, FOUR_SLOTS) == RouteSupport(764, 764, 0, 0, 0, 8)
    assert route_support(first, FOUR_SLOTS) == RouteSupport(764, 0, 8, 0, 8, 0)
    assert route_support(eos, FOUR_SLOTS) == RouteSupport(764, 764, 8, 0, 0, 0)


@pytest.mark.parametrize(
    ("flips", "slots"),
    [
        pytest.param(toy_flips().astype(np.uint8), FOUR_SLOTS, id="dtype"),
        pytest.param(toy_flips()[..., :191], FOUR_SLOTS, id="slot_axis"),
        pytest.param(toy_flips(), FOUR_SLOTS[:3], id="rows"),
        pytest.param(toy_flips(), FOUR_SLOTS.astype(np.int32), id="slot_dtype"),
        pytest.param(toy_flips(), np.where(FOUR_SLOTS == 3, 4, FOUR_SLOTS).astype(np.int64), id="slot_sum"),
    ],
)
def test_route_support_rejects_malformed_inputs(flips: BoolArray, slots: IntArray) -> None:
    with pytest.raises(ValueError):
        route_support(flips, slots)


MARGINS: tuple[tuple[int, int, int, int, float], ...] = (
    (0, 0, 0, 5, 2.0), (0, 0, 1, 5, 1.5), (0, 0, 2, 5, 0.25), (0, 0, 2, 7, 1.0), (0, 0, 1, 190, 3.0),
    (1, 1, 0, 3, 2.0), (1, 1, 1, 4, 1.5), (1, 1, 2, 4, 2.5),
    (2, 0, 2, 100, 1.5), (2, 0, 0, 150, 2.0), (2, 1, 0, 91, 3.0), (2, 1, 2, 190, 0.5),
    (3, 0, 0, 95, 2.5), (3, 0, 2, 95, 1.0), (3, 0, 1, 95, 0.125), (3, 1, 1, 120, 0.75),
)  # fmt: skip
HARMFUL = ((0, 0, 5), (0, 0, 190), (1, 1, 3), (2, 0, 150), (3, 0, 95), (3, 1, 120))


@dataclass(frozen=True)
class Events:
    flips: BoolArray
    slots: IntArray
    positions: IntArray
    harm: FloatArray
    runtime: Margins
    baseline: Margins
    cohort: IntArray

    def run(self) -> tuple[EventAUC, ...]:
        return event_aucs(
            self.flips, self.slots, self.positions, self.harm, self.runtime, self.baseline, self.cohort
        )


def events_panel() -> Events:
    runtime = np.full((4, 2, 3, 192), 4.0, dtype=np.float32)
    for i, d, layer, t, value in MARGINS:
        runtime[i, d, layer, t] = value
    harm = np.full((4, 2, 191), -1.0)
    for cell in HARMFUL:
        harm[cell] = 0.5
    harm[2, 1, 190] = 0.0
    cohort = np.array([3, 0, 2], dtype=np.int64)
    baseline: Margins = runtime[cohort] + np.float32(0.5)
    baseline[1, 0, 1, 190] = 0.5
    baseline[2, 0, 2, 100] = 4.5
    baseline[0, 0, 0, 95] = 1.0
    positions = np.array([10, 20, 10, 30], dtype=np.int64)
    return Events(toy_flips(), FOUR_SLOTS, positions, harm, runtime, baseline, cohort)


def auc_fields(scores: list[float], labels: list[bool]) -> tuple[object, ...]:
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    greater = sum(p > q for p, q in product(pos, neg))
    ties = sum(p == q for p, q in product(pos, neg))
    pairs = len(pos) * len(neg)
    zeros = sum(s == 0.0 for s in scores)
    return (len(scores), len(pos), len(set(scores)), zeros, ties, pairs, (greater + 0.5 * ties) / pairs)


def stat_fields(s: TokenAUC) -> tuple[object, ...]:
    return (s.n, s.positive, s.levels, s.zeros, s.ties, s.pairs, s.auroc)


def flat(rows: tuple[EventAUC, ...]) -> list[tuple[object, ...]]:
    return [(r.event, r.population, r.source, r.sites, stat_fields(r.stats)) for r in rows]


def events_oracle(e: Events) -> list[tuple[object, ...]]:
    found: dict[str, list[tuple[int, int, int]]] = {"first": [], "all": []}
    for i, d in product(range(len(e.slots)), range(2)):
        ts = [t for t in range(int(e.slots[i, d]), 191) if e.flips[i, d, :, t].any()]
        found["all"] += [(i, d, t) for t in ts]
        found["first"] += [(i, d, t) for t in ts[:1]]
    cohort = [int(c) for c in e.cohort]
    out: list[tuple[object, ...]] = []
    for event, (population, source) in product(
        ("first", "all"), (("full", "D_16"), ("cohort739", "D_16"), ("cohort739", "A_32"))
    ):
        keep = [x for x in found[event] if population == "full" or x[0] in cohort]
        scores: list[float] = []
        for i, d, t in keep:
            margins = e.runtime[i] if source == "D_16" else e.baseline[cohort.index(i)]
            scores.append(-min(float(margins[d, k, t]) for k in range(3) if e.flips[i, d, k, t]))
        labels = [bool(e.harm[i, d, t] > 0) for i, d, t in keep]
        sites = len({int(e.positions[i]) for i, _, _ in keep})
        out.append((event, population, source, sites, auc_fields(scores, labels)))
    return out


def test_event_aucs_match_enumeration() -> None:
    e = events_panel()
    assert flat(e.run()) == events_oracle(e)


def test_event_aucs_hand_worked_values() -> None:
    got = events_panel().run()
    assert len(got) == 6
    assert [(r.event, r.population, r.source) for r in got[:3]] == [
        ("first", "full", "D_16"),
        ("first", "cohort739", "D_16"),
        ("first", "cohort739", "A_32"),
    ]
    assert [r.sites for r in got[:3]] == [3, 2, 2]
    assert stat_fields(got[0].stats) == (6, 4, 5, 0, 1, 8, 0.8125)
    assert stat_fields(got[1].stats) == (5, 3, 4, 0, 1, 6, 5.5 / 6)
    assert stat_fields(got[2].stats) == (5, 3, 5, 0, 0, 6, 1.0)
    assert [r.stats.n for r in got[3:]] == [11, 9, 9]


def test_event_aucs_partner_rows_share_events() -> None:
    got = events_panel().run()
    for start in (0, 3):
        full, runtime, fp32 = got[start : start + 3]
        assert (runtime.stats.n, runtime.stats.positive, runtime.sites) == (
            fp32.stats.n,
            fp32.stats.positive,
            fp32.sites,
        )
        assert full.stats.n > runtime.stats.n
        assert stat_fields(runtime.stats) != stat_fields(fp32.stats)


def test_event_aucs_ignore_cohort_order() -> None:
    e = events_panel()
    order = np.array([2, 0, 1])
    permuted = replace(e, cohort=e.cohort[order], baseline=e.baseline[order])
    assert flat(permuted.run()) == flat(e.run())


def poked(a: Margins, index: Cell, value: float) -> Margins:
    out = a.copy()
    out[index] = value
    return out


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda e: replace(e, cohort=np.array([3, 0, 3], dtype=np.int64)), id="duplicate"),
        pytest.param(lambda e: replace(e, cohort=np.array([3, 0, 4], dtype=np.int64)), id="high"),
        pytest.param(lambda e: replace(e, cohort=np.array([-1, 0, 2], dtype=np.int64)), id="negative"),
        pytest.param(lambda e: replace(e, cohort=e.cohort.astype(np.int32)), id="cohort_dtype"),
        pytest.param(lambda e: replace(e, runtime=e.runtime.astype(np.float64)), id="runtime_dtype"),
        pytest.param(lambda e: replace(e, baseline=e.baseline.astype(np.float64)), id="baseline_dtype"),
        pytest.param(lambda e: replace(e, baseline=e.baseline[:2]), id="baseline_rows"),
        pytest.param(lambda e: replace(e, positions=e.positions[:3]), id="positions"),
        pytest.param(lambda e: replace(e, harm=e.harm[:, :, :190]), id="harm_shape"),
        pytest.param(lambda e: replace(e, flips=e.flips.astype(np.uint8)), id="flip_dtype"),
        pytest.param(lambda e: replace(e, harm=np.full_like(e.harm, -1.0)), id="one_class"),
        pytest.param(lambda e: replace(e, runtime=poked(e.runtime, (0, 0, 0, 5), np.nan)), id="nonfinite"),
        pytest.param(
            lambda e: replace(e, runtime=poked(e.runtime, (0, 0, 0, 5), np.inf)), id="inf_beside_finite"
        ),
        pytest.param(
            lambda e: replace(e, baseline=poked(e.baseline, (0, 0, 0, 95), np.inf)), id="inf_baseline"
        ),
        pytest.param(
            lambda e: replace(e, slots=np.array([[4, 188], [188, 3], [100, 91], [91, 100]], dtype=np.int64)),
            id="slot_sum",
        ),
    ],
)
def test_event_aucs_rejects_invalid_inputs(change: Callable[[Events], Events]) -> None:
    with pytest.raises(ValueError):
        change(events_panel()).run()
