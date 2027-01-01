"""Replay of archived slot-pooled margin, overlap and spline aggregates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TypeVar

import numpy as np
import torch
from numpy.typing import NDArray

from progen3_moe import artifacts
from progen3_moe.analysis.confounds import binary_auc, margin_features, pool_slots
from progen3_moe.analysis.overlap import contingency, mantel_haenszel
from progen3_moe.analysis.sensitivity import StratifiedAUC, TokenAUC, stratified_auc
from progen3_moe.analysis.splines import spline_odds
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
from progen3_moe.reports import CsvLayoutError, InputTable, Inventory, Row
from progen3_moe.resampling import draw_sites

__all__ = ["RouteFiles", "SlotChecks", "TargetFiles", "verify_slots"]

_F = NDArray[np.float64]
_I = NDArray[np.int64]
_B = NDArray[np.bool_]
_U = NDArray[np.uint8]
_T = TypeVar("_T", bound=np.generic)
_ROWS, _PAIRED, _SHAPE = 3453, 739, (3453, 2, 17, 192, 2)
_PINS = (
    "61ad647d1d9ab39a4cb825d89dc519f6f430aacb69d70630a11abbaaaa3d5ae9",
    "91c86316b14f007fe2569a918b7359a5dfdbf1500fbe0715167c794a2df6f664",
    "c4420da897985d17024bc8f5ea428f67a48169cc19a8321fa064a66673a7bd07",
)
_FEATURES = ("neg_min", "max_w2", "count_le", "frac_le", "zero_count", "neg_p01", "neg_p05")


@dataclass(frozen=True, slots=True)
class RouteFiles:
    """Wild-type pack, baseline routes and runtime routes."""

    wild: Path
    baseline: Path
    runtime: Path


@dataclass(frozen=True, slots=True)
class TargetFiles:
    """Native A_32 and precision per-target log-likelihood arrays, and E_fix expert index pairs."""

    baseline: Path
    precision: Path
    router: Path


@dataclass(frozen=True, slots=True)
class SlotChecks:
    """Counts of verified aggregates and the saturation control values."""

    margins: int
    overlap: int
    splines: int
    separated: int
    tau: float
    min_zero: int
    max_half: int
    targets: int = 0

    def __post_init__(self) -> None:
        counts = (self.margins, self.overlap, self.splines, self.separated, self.targets)
        if min(*counts, self.min_zero, self.max_half) < 0:
            raise ValueError("counts must be nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class _Table:
    ids: tuple[str, ...]
    pos: _I
    sm: _I
    cal: _B
    harm: _B
    top: _B


def _read(rows: tuple[Row, ...]) -> _Table:
    if len(rows) != _ROWS:
        raise ValueError("unexpected variant table layout")
    names = [n for n in rows[0] if n.endswith("_nll_harm")]
    if len(names) != 1:
        raise ValueError("unexpected variant table layout")
    return _Table(
        tuple(r["variant_id"] for r in rows),
        np.array([int(r["pos_real"]) for r in rows], dtype=np.int64),
        np.array([[int(r["s_m_fwd"]), int(r["s_m_rev"])] for r in rows], dtype=np.int64),
        np.array([r["in_cal_200"] == "True" for r in rows], dtype=np.bool_),
        np.array([float(r[names[0]]) > 0 for r in rows], dtype=np.bool_),
        np.array([r["abs_dS_D16_vs_D32_ge_P90"] == "True" for r in rows], dtype=np.bool_),
    )


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("expected a mapping")
    return value


def _load(path: Path) -> Mapping[str, object]:
    return _mapping(torch.load(path, map_location="cpu", weights_only=True, mmap=True))


def _tensor(obj: Mapping[str, object], key: str) -> torch.Tensor:
    value = obj.get(key)
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"missing tensor: {key!r}")
    return value


def _cols(row: Mapping[str, str], **found: float | None) -> None:
    for col, value in found.items():
        if value is None or float(row[col]).hex() != float(value).hex():
            raise ValueError(f"archived value mismatch: {col!r}")


def _matrix(x: NDArray[_T], i: _I, d: _I, t: _I) -> NDArray[_T]:
    out: NDArray[_T] = x[i, d, :, t].T.copy()
    return out


def _auc_rows(
    inv: Inventory, pop: str, labels: tuple[_B, _B], pos: _I, feats: tuple[tuple[str, _F], ...]
) -> int:
    draws = draw_sites(len(np.unique(pos)))
    for task, label in zip(("harm", "top_decile"), labels, strict=True):
        for name, x in feats:
            row = inv.one("margins", population=pop, task=task, feature=name)
            est = binary_auc(x, label, pos, draws)
            shape, levels = (int(row["n"]), int(row["positives"]), int(row["levels"])), np.unique(x).size
            if shape != (x.size, int(label.sum()), levels):
                raise ValueError("margin support mismatch")
            saturated = name in ("neg_min", "D_neg_min")
            if row["support"] != ("constant" if levels < 2 else "saturated" if saturated else "variable"):
                raise ValueError("margin support label mismatch")
            _cols(row, auroc=est.estimate, low=est.lo, high=est.hi)
    return 2 * len(feats)


def _replay(
    inv: Inventory, routes: RouteFiles, tab: _Table, ix: _I, paired: Mapping[str, object]
) -> tuple[int, int, int]:
    base = np.asarray(np.memmap(routes.baseline, dtype=np.uint8, mode="r", shape=_SHAPE)[ix])
    run = np.asarray(np.memmap(routes.runtime, dtype=np.uint8, mode="r", shape=_SHAPE)[ix])
    sm, q = tab.sm[ix], np.arange(192)
    i, d, t = (v.astype(np.int64) for v in np.where((q > sm[:, :, None]) & (q <= 190)))
    s = tab.pos[ix][i]
    domain, dist = (s > 166).astype(np.int64), t - sm[i, d]
    flips = _tensor(paired, "ctx_flip").numpy()
    if flips.dtype != np.bool_:
        raise ValueError("context flips must be boolean")
    bio = _matrix(flips, i, d, t)
    numeric = _matrix((np.sort(base, -1) != np.sort(run, -1)).any(-1), i, d, t)
    pack = _mapping(_mapping(_load(routes.wild).get("pack")).get("A_32"))
    pairs: dict[str, tuple[_F, _F]] = {}
    for key in ("lm", "pm"):
        sides = np.stack([_tensor(_mapping(pack.get(x)), key).numpy() for x in ("fwd", "rev")])
        mutant = _matrix(_tensor(paired, "a_" + key).numpy(), i, d, t)
        pairs[key] = (sides[d, :, t].T.copy().astype(np.float64), mutant.astype(np.float64))
    draws = draw_sites(len(np.unique(s)))
    for row in inv.tables["overlap"]:
        name = row["adjustment"]
        kind = name.removeprefix("prob_")
        prefix = kind.rstrip("0123456789")
        w, m = pairs["pm" if name.startswith("prob_") else "lm"]
        margins = {"raw": (), "wt": (w,), "mut": (m,), "joint": (m, w)}[prefix]
        table = contingency(bio, numeric, s, domain, margins, int(kind[len(prefix) :] or 1))
        fit = mantel_haenszel(table, draws)
        if (int(row["occupied"]), int(row["overlapping"])) != (fit.occupied, fit.overlap_strata):
            raise ValueError("overlap support mismatch")
        _cols(row, events=float(fit.events_supported))
        _cols(row, odds_ratio=fit.odds.estimate, low=fit.odds.lo, high=fit.odds.hi)
        _cols(row, risk_ratio=fit.risk.estimate, risk_low=fit.risk.lo, risk_high=fit.risk.hi)
    w, m = pairs["lm"]
    separated = 0
    for row in inv.tables["splines"]:
        name, knots = row["adjustment"], row["knots"]
        margins = {"wt": (w,), "mut": (m,), "joint": (w, m)}[name]
        sp = spline_odds(bio, numeric, s, domain, d, dist, margins, reduced=knots == "reduced")
        if row["converged"] != str(sp.converged):
            raise ValueError("spline convergence mismatch")
        separated += not sp.converged
        if sp.converged:
            _cols(row, cluster_se=sp.cluster_se, odds_ratio=sp.odds, low=sp.lo, high=sp.hi)
        elif (int(row["zero_event_P75_n"]), int(row["zero_event_P90_n"])) != sp.zero_events:
            raise ValueError("spline zero-event mismatch")
    return len(inv.tables["overlap"]), len(inv.tables["splines"]), separated


def _match(
    row: Row, obj: TargetMeans | RouteSupport | StratifiedAUC | TokenAUC, at: int | None = None
) -> None:
    """Integer fields equal their archived columns and float fields agree bit for bit."""
    for f in fields(obj):
        value = getattr(obj, f.name)
        value = value if at is None else value[at]
        if isinstance(value, int | np.integer):
            if int(row[f.name]) != int(value):
                raise ValueError(f"archived count mismatch: {f.name!r}")
        elif isinstance(value, float):
            _cols(row, **{f.name: value})
        else:
            raise TypeError(f"non-numeric field: {f.name!r}")


def _filled(obj: Mapping[str, object], n: int) -> None:
    flag = _tensor(obj, "filled")
    if flag.dtype != torch.bool or tuple(flag.shape) != (n,) or not bool(flag.all()):
        raise ValueError("artifact rows must all be filled")


def _f64(x: torch.Tensor, shape: tuple[int, ...]) -> _F:
    if x.dtype != torch.float64 or tuple(x.shape) != shape:
        raise ValueError("unexpected log-likelihood layout")
    out: _F = x.numpy()
    return out


def _ll(arm: Mapping[str, object]) -> _F:
    _filled(arm, _ROWS)
    return _f64(_tensor(arm, "ll"), (_ROWS, 2, 191))


def _target_arrays(
    files: TargetFiles, wild: Path, tab: _Table, rt: Mapping[str, object], pt: Mapping[str, object]
) -> tuple[_F, _F]:
    """Arm log-likelihoods of shape (arm, row, side, target) and wild-type ones (arm, side, target)."""
    base, prec = _load(files.baseline), _load(files.precision)
    for art in (base, prec, rt):
        ids = art.get("ids")
        if not isinstance(ids, list) or tuple(ids) != tab.ids:
            raise ValueError("artifact ids must equal table ids")
    _filled(rt, _ROWS)
    _filled(pt, _PAIRED)
    arms = _mapping(prec.get("arms"))
    ll = np.stack([_ll(base), *(_ll(_mapping(arms.get(a))) for a in TARGET_ARMS[1:])])
    pack = _mapping(_load(wild).get("pack"))
    packed = [_mapping(pack.get("A_16" if a == "D_16" else a)) for a in TARGET_ARMS]
    sides = [[_f64(_tensor(_mapping(p.get(k)), "ll"), (191,)) for k in ("fwd", "rev")] for p in packed]
    return ll, np.stack([np.stack(s) for s in sides])


def _code(path: Path) -> _U:
    """Order-free top-pair code min * 8 + max over the last axis."""
    top = np.memmap(path, dtype=np.uint8, mode="r", shape=_SHAPE)
    lo, hi = np.minimum(top[..., 0], top[..., 1]), np.maximum(top[..., 0], top[..., 1])
    if int(top.max()) >= 8 or (lo == hi).any():
        raise ValueError("expert ids must be distinct and below 8")
    return np.asarray(lo * 8 + hi, dtype=np.uint8)


def _target_flips(routes: RouteFiles, files: TargetFiles) -> tuple[_B, _B]:
    """Unordered top-two pair changes of D_16 and E_fix versus A_32, shaped (row, side, layer, slot)."""
    base = _code(routes.baseline)
    return _code(routes.runtime) != base, _code(files.router) != base


def _terms(inv: Inventory, tab: _Table, rows: tuple[Row, ...], ll: _F, wild: _F) -> int:
    names = ("LL_{}_bidir", "wt_LL_{}_bidir", "S_{}_bidir")
    raw, wt, cen = (
        np.array([[float(r[p.format(a)]) for a in TARGET_ARMS] for r in rows], dtype=np.float64)
        for p in names
    )
    if (wt != wt[0]).any():
        raise ValueError("wild-type totals must be constant over variants")
    means = target_means(ll, wild, tab.sm, raw, wt[0], cen)
    for k, term in enumerate(TERMS):
        _match(inv.one("target_terms", term=term), means, k)
    return len(TERMS)


def _support(inv: Inventory, tab: _Table, flips: tuple[tuple[str, _B], ...]) -> int:
    positions = int(np.unique(tab.pos).size)
    for arm, flip in flips:
        found = route_support(flip, tab.sm)
        row = inv.one("route_support", arm=arm)
        _match(row, found)
        if int(row["positions"]) != positions:
            raise ValueError("route support position mismatch")
        if (row["clean_support"] == "absent_support") != (found.clean_targets == 0):
            raise ValueError("route support label mismatch")
    return len(flips)


def _strata(inv: Inventory, tab: _Table, feats: Mapping[str, _F], flips: _B) -> int:
    """Within-position AUROCs of margin features and the flip count over slots sm..190 per variant."""
    q = np.arange(192)
    post = (q >= tab.sm[:, :, None]) & (q <= 190)
    count = (flips & post[:, :, None, :]).sum((1, 2, 3)).astype(np.float64)
    named = (("neg_p05", feats["neg_p05"]), ("count_le", feats["count_le"]), ("flip_count", count))
    for task, label in (("harm", tab.harm), ("top_decile", tab.top)):
        for name, x in named:
            row = inv.one("position_auc", task=task, feature=name)
            _match(row, stratified_auc(tab.pos, label, x.astype(np.float64)))
    return 2 * len(named)


def _tokens(inv: Inventory, events: tuple[EventAUC, ...]) -> int:
    for e in events:
        row = inv.one("token_auc", event=e.event, population=e.population, source=e.source)
        if int(row["sites"]) != e.sites:
            raise ValueError("token support mismatch")
        _match(row, e.stats)
    return len({(e.event, e.population, e.source) for e in events})


def verify_slots(
    inv: Inventory,
    variants: Path | InputTable,
    runtime: Path,
    paired: Path,
    routes: RouteFiles | None = None,
    targets: TargetFiles | None = None,
) -> SlotChecks:
    """Replay archived margin AUROCs and saturation controls.

    With routes, also overlap and splines. With targets, also term means, route support and AUROCs.
    """
    if targets is not None and routes is None:
        raise ValueError("targets require routes")
    if routes is not None:
        for path, pin in zip((routes.wild, routes.baseline, routes.runtime), _PINS, strict=True):
            if artifacts.sha256(path) != pin:
                raise ValueError("route digest mismatch")
    try:
        variant_table = inv.read_csv("precision_scores", variants)
    except CsvLayoutError as err:
        raise ValueError("unexpected variant table layout") from err
    inv.check_input("runtime_margins", runtime)
    inv.check_input("paired_margins", paired)
    if targets is not None:
        inv.check_input("baseline_targets", targets.baseline)
        inv.check_input("precision_targets", targets.precision)
        inv.check_input("router_routes", targets.router)
    tab, rt, pt = _read(variant_table.rows), _load(runtime), _load(paired)
    lm, w2, pm = (pool_slots(_tensor(rt, k).numpy(), tab.sm) for k in ("lm", "w2", "pm"))
    tau, feats = margin_features(lm, w2, tab.cal)
    _cols(inv.one("controls", comparison="margins", metric="tau"), value=tau)
    z = {"min_zero": lm.min(1) == 0, "min_prob_zero": pm.min(1) == 0, "max_half": w2.max(1) == 0.5}
    found: dict[str, int] = {}
    for name, hit in z.items():
        key, found[name] = f"saturation_{name}", int(hit.sum())
        if int(inv.one("controls", comparison=key, metric="n")["value"]) != found[name]:
            raise ValueError("saturation count mismatch")
        _cols(inv.one("controls", comparison=key, metric="fraction"), value=found[name] / hit.size)
    ids, lookup = pt.get("ids"), {v: k for k, v in enumerate(tab.ids)}
    if not isinstance(ids, list | tuple) or len(ids) != _PAIRED or not set(ids) <= lookup.keys():
        raise ValueError("paired ids must name table rows")
    ix = np.array([lookup[v] for v in ids], dtype=np.int64)
    if np.unique(ix).size != _PAIRED:
        raise ValueError("paired ids must be distinct")
    a_min: _F = -pool_slots(_tensor(pt, "a_lm").numpy(), tab.sm[ix]).min(1).astype(float)
    cohort = (("A_neg_min", a_min), *((f"D_{k}", feats[k][ix]) for k in ("neg_min", "count_le")))
    full = tuple((k, feats[k]) for k in _FEATURES)
    margins = _auc_rows(inv, "full", (tab.harm, tab.top), tab.pos, full)
    margins += _auc_rows(inv, "cohort739", (tab.harm[ix], tab.top[ix]), tab.pos[ix], cohort)
    counts = (0, 0, 0) if routes is None else _replay(inv, routes, tab, ix, pt)
    if (margins, *counts) not in ((20, 0, 0, 0), (20, 20, 5, 2)):
        raise ValueError("unexpected margin, overlap or spline row counts")
    checked = 0
    if targets is not None and routes is not None:
        ll, wild = _target_arrays(targets, routes.wild, tab, rt, pt)
        d16, fixed = _target_flips(routes, targets)
        lm, a_lm = _tensor(rt, "lm").numpy(), _tensor(pt, "a_lm").numpy()
        events = event_aucs(d16, tab.sm, tab.pos, ll[2] - ll[3], lm, a_lm, ix)
        matched = (
            _terms(inv, tab, variant_table.rows, ll, wild),
            _support(inv, tab, (("D_16", d16), ("E_fix", fixed))),
            _tokens(inv, events),
            _strata(inv, tab, feats, d16),
        )
        names = ("target_terms", "route_support", "token_auc", "position_auc")
        sizes = tuple(len(inv.tables[n]) for n in names)
        if sizes != (8, 2, 6, 6) or matched != sizes:
            raise ValueError("unexpected target row counts")
        checked = sum(matched)
    return SlotChecks(margins, *counts, tau, found["min_zero"], found["max_half"], checked)
