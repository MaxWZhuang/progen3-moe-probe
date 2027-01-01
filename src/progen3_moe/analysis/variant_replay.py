"""Replay of archived regression, drift and shortlist aggregates from the pinned per-variant scores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from ..reports import InputTable, Inventory, Row
from ..resampling import draw_sites
from ..types import FloatArray, IntArray
from .confounds import Estimate, Slope, corrections, rho_differences, suffix_fit
from .endpoints import PRECISION_ARMS, precision_endpoints
from .selection import assay_shortlist, compare_shortlists
from .sensitivity import rank_shift

_ROWS, _FINITE, _FINITE_SITES, _COMMON, _COMMON_SITES = 3453, 3066, 184, 2934, 183
_FITS, _DRIFT, _SELECTION, _LENGTH, _SLOT_SUM = 45, 50, 15, 188, 191
_UTILITY, _FIDELITY, _RANKS, _TOP, _SUPPORT = 18, 49, 4, 50, 6
_RANK_ARMS, _MIN_SIZES = ("C_num", "D_16"), (1, 10)
_SUPPORT_ARMS = ("D_16", "D_16_dyn")
_POOL = "common_three"
_ARMS = ("C_num", "D_16", "B_num", "E_fix", "D_16_dyn")
_DIRECTIONS = ("fwd", "rev", "bidir")
_ABUNDANCE = "assay_AbundancePCA_value"
_MOCHI = "assay_MoCHI_ddG_f_value"
_RAF1 = "assay_RAF1_BindingPCA_value"
_ASSAYS = (("AbundancePCA", _ABUNDANCE), ("MoCHI -ddG_f", _MOCHI), ("RAF1 BindingPCA", _RAF1))
_RAF1_DDG_B = ("RAF1 -ddG_b", "assay_RAF1_ddG_b_value")
_ENDPOINT_FIELDS = (
    "n_assayed",
    "n_eligible",
    "sites",
    "valid",
    "degenerate",
    "estimate",
    "low",
    "high",
    "se",
)
_SUPPORT_COUNTS = ("n_candidates", "candidate_sites", "k", "turnover", "max_same_site", "min_cross_site")
_SUPPORT_VALUES = ("G", "HVR", "quantile", "low", "high", "dedup", "dedup_low", "dedup_high")
_RANK_FIELDS = ("n", "sites", "global_rho", "means_rho", "pooled_centered_rho")


@dataclass(frozen=True, slots=True)
class VariantChecks:
    """Counts of archived rows reproduced bit for bit, one field per replayed table."""

    fits: int
    drift: int
    selection: int
    paired: int = 0
    site_ranks: int = 0
    assay_selection: int = 0

    def __post_init__(self) -> None:
        counts = (self.fits, self.drift, self.selection, self.paired, self.site_ranks, self.assay_selection)
        if min(counts) < 0:
            raise ValueError("counts must be nonnegative")


def _col(rows: Sequence[Row], name: str) -> FloatArray:
    return np.array([float(r[name]) if r[name] else np.nan for r in rows], dtype=np.float64)


def _match(label: str, got: Sequence[float], row: Row, names: Sequence[str]) -> None:
    for value, name in zip(got, names, strict=True):
        if float(value).hex() != float(row[name]).hex():
            raise ValueError(f"mismatch in {label} {name}")


def _unique(inv: Inventory, table: str, label: str, **keys: str) -> Row:
    try:
        return inv.one(table, **keys)
    except ValueError as err:
        raise ValueError(f"no unique {table} row for {label}") from err


def _estimate(label: str, est: Estimate, row: Row) -> None:
    _match(label, (est.estimate, est.lo, est.hi), row, ("estimate", "low", "high"))


def _check_fit(label: str, slope: Slope, spec: Row, n: int, sites: int) -> None:
    rate = slope.per_100_residues
    _match(label, (n, sites), spec, ("n", "sites"))
    fitted = (slope.intercept, rate.estimate, rate.lo, rate.hi, slope.r2)
    _match(label, fitted, spec, ("intercept", "slope_per100", "low", "high", "r2"))
    if (slope.baseline_coef is None) != (not spec["baseline"]):
        raise ValueError(f"mismatch in {label} baseline")
    if slope.baseline_coef is not None:
        _match(label, (slope.baseline_coef,), spec, ("baseline",))


def _positions(rows: Sequence[Row], ids: Sequence[str]) -> IntArray:
    """Site per variant: pos_real covers 2..188, s_m_fwd = pos_real + 1 and s_m_rev = 191 - s_m_fwd."""
    if len(rows) != _ROWS or len(set(ids)) != _ROWS or not all(i.strip() for i in ids):
        raise ValueError("variant_id must be nonblank and distinct over 3453 rows")
    pos = np.array([int(r["pos_real"]) for r in rows], dtype=np.int64)
    if not np.array_equal(np.unique(pos), np.arange(2, _LENGTH + 1)):
        raise ValueError("pos_real must cover exactly positions 2 through 188")
    fwd, rev = _col(rows, "s_m_fwd"), _col(rows, "s_m_rev")
    if not np.array_equal(fwd, pos + 1) or not np.array_equal(rev, _SLOT_SUM - fwd):
        raise ValueError("s_m_fwd must equal pos_real + 1 and s_m_rev must equal 191 - s_m_fwd")
    return pos


def _common_index(rows: Sequence[Row], ids: Sequence[str], pos: IntArray, y: FloatArray) -> IntArray:
    """Rows finite in all three assays sorted by variant_id; the stored flag must equal that mask."""
    if not {r["in_common_3_assays"] for r in rows} <= {"True", "False"}:
        raise ValueError("in_common_3_assays must be exactly True or False")
    mask = np.array([r["in_common_3_assays"] == "True" for r in rows])
    finite = np.isfinite(y) & np.isfinite(_col(rows, _MOCHI)) & np.isfinite(_col(rows, _RAF1))
    if not np.array_equal(mask, finite):
        raise ValueError("in_common_3_assays differs from the finite three-assay intersection")
    if mask.sum() != _COMMON or len(np.unique(pos[mask])) != _COMMON_SITES:
        raise ValueError("unexpected common-intersection support")
    order = sorted(np.flatnonzero(mask).tolist(), key=lambda i: ids[i])
    return np.array(order, dtype=np.int64)


def _replay_fits(inv: Inventory, rows: Sequence[Row], pos: IntArray, y: FloatArray) -> tuple[int, int]:
    """Refit suffix slopes and corrections on the full support; rho differences on finite y."""
    ok = np.isfinite(y)
    sites = len(np.unique(pos))
    draws, ok_draws = draw_sites(sites), draw_sites(len(np.unique(pos[ok])))
    fits = drift = 0
    for arm, direction in product(_ARMS, _DIRECTIONS):
        reference = _col(rows, f"S_A_32_{direction}")
        comparison = _col(rows, f"S_{arm}_{direction}")
        suffix = _LENGTH - _col(rows, "s_m_rev" if direction == "rev" else "s_m_fwd")
        delta = comparison - reference
        bases: dict[str, FloatArray | None] = {
            "simple": None,
            "adjusted": reference,
            "midpoint": (reference + comparison) / 2,
        }
        # Archived intervals come from per-site moment sums, whose rounding differs from the direct solve.
        slopes = {
            fit: suffix_fit(suffix, delta, pos, draws, base, solver="moments")
            for fit, base in bases.items()
        }
        for fit, slope in slopes.items():
            spec = inv.one("regressions", arm=arm, direction=direction, fit=fit)
            _check_fit(f"{arm} {direction} {fit}", slope, spec, len(rows), sites)
            fits += 1
        rate = slopes["simple"].per_100_residues
        spec = inv.one("drift", arm=arm, direction=direction, quantity="slope_per_100")
        _estimate(f"{arm} {direction} simple", rate, spec)
        drift += 1
        if direction != "bidir":
            continue
        tail = _col(rows, f"R4_{arm}_bidir") - _col(rows, "R4_A_32_bidir")
        scores = corrections(suffix, pos, reference, comparison, tail, rate.estimate)
        others = [s[ok] for s in scores.values()]
        diffs = rho_differences(y[ok], reference[ok], others, pos[ok], ok_draws)
        for name, diff in zip(scores, diffs, strict=True):
            spec = inv.one("drift", arm=arm, direction=direction, quantity=name)
            _estimate(f"{arm} {name}", diff, spec)
            drift += 1
    if fits != _FITS or drift != _DRIFT:
        raise ValueError("unexpected specification count")
    return fits, drift


def _replay_selection(
    inv: Inventory, rows: Sequence[Row], ids: Sequence[str], pos: IntArray, index: IntArray
) -> int:
    """Top-50 shortlist contrasts against A_32 on the common cohort with one set of site draws."""
    cohort = [ids[i] for i in index.tolist()]
    site = pos[index]
    draws = draw_sites(_COMMON_SITES)
    reference = _col(rows, "S_A_32_bidir")[index]
    shape = (len(cohort), len(np.unique(site)), _TOP)
    checked = 0
    for arm, (assay, column) in product(_ARMS, _ASSAYS):
        label = f"{arm} {assay}"
        spec = inv.one("selection", arm=arm, assay=assay)
        if spec["pool"] != _POOL:
            raise ValueError(f"mismatch in {label} pool")
        _match(label, shape, spec, ("n_candidates", "candidate_sites", "k"))
        score = _col(rows, f"S_{arm}_bidir")[index]
        found = compare_shortlists(cohort, reference, score, _col(rows, column)[index], site, draws)
        _match(label, (found.turnover,), spec, ("turnover",))
        triples = (
            (found.jaccard, ("jaccard", "jaccard_dedup_low", "jaccard_dedup_high")),
            (found.weighted, ("quantile_delta", "quantile_low", "quantile_high")),
            (found.deduplicated, ("dedup_delta", "dedup_low", "dedup_high")),
        )
        for interval, names in triples:
            _match(label, (interval.estimate, interval.ci_low, interval.ci_high), spec, names)
        checked += 1
    return checked


def _assay_selection(inv: Inventory, rows: Sequence[Row], ids: Sequence[str], pos: IntArray) -> int:
    """Top-50 outcome shortlists against A_32 on each assay's own finite rows with its own site draws."""
    reference = _col(rows, "S_A_32_bidir")
    checked = 0
    for assay, column in _ASSAYS:
        index = np.flatnonzero(np.isfinite(_col(rows, column)))
        cohort = [ids[i] for i in index.tolist()]
        site = pos[index]
        n_sites = len(np.unique(site))
        draws = draw_sites(n_sites)
        outcome = _col(rows, column)[index]
        for arm in _SUPPORT_ARMS:
            label = f"{arm} {assay}"
            spec = _unique(inv, "selection_support", label, arm=arm, assay=assay, pool="assay_finite")
            score = _col(rows, f"S_{arm}_bidir")[index]
            found = assay_shortlist(cohort, reference[index], score, outcome, site, draws)
            if str(found.excludes_point) != spec["excludes_point"] or found.valid_dedup != draws.shape[0]:
                raise ValueError(f"mismatch in {label} excludes_point")
            head = (len(cohort), n_sites, _TOP, found.turnover, found.max_same_site, found.min_cross_site)
            tail = (
                found.g_contribution,
                found.hvr_contribution,
                found.estimate,
                found.quantile_low,
                found.quantile_high,
                found.estimate,
                found.dedup_low,
                found.dedup_high,
            )
            _match(f"selection_support {label}", head, spec, _SUPPORT_COUNTS)
            _match(f"selection_support {label}", tail, spec, _SUPPORT_VALUES)
            checked += 1
    if checked != _SUPPORT:
        raise ValueError("unexpected selection_support row count")
    return checked


def _replay_endpoints(inv: Inventory, rows: Sequence[Row], pos: IntArray) -> int:
    """Replay all paired endpoints of four assays; each archived row matches exactly one estimate."""
    scores = {arm: _col(rows, f"S_{arm}_bidir") for arm in PRECISION_ARMS}
    seen: set[tuple[str, ...]] = set()
    for assay, column in (*_ASSAYS, _RAF1_DDG_B):
        for ep in precision_endpoints(pos, _col(rows, column), scores, assay=assay):
            keys = {"assay": ep.assay, "measure": ep.measure, "n_boot": str(ep.interval.n_boot)}
            if ep.arm is None:
                table = "precision_utility"
            else:
                table = "fidelity"
                keys["arm"] = ep.arm
            label = " ".join(keys.values())
            if (table, *keys.values()) in seen:
                raise ValueError(f"duplicate {table} endpoint {label}")
            seen.add((table, *keys.values()))
            iv = ep.interval
            counts = (ep.n_assayed, ep.n_eligible, iv.n_units, iv.n_valid_draws, iv.n_degenerate_draws)
            got = (*counts, iv.estimate, iv.ci_low, iv.ci_high, iv.se)
            _match(f"{table} {label}", got, _unique(inv, table, label, **keys), _ENDPOINT_FIELDS)
    utility = sum(key[0] == "precision_utility" for key in seen)
    if (utility, len(seen) - utility) != (_UTILITY, _FIDELITY):
        raise ValueError("unexpected paired endpoint count")
    return len(seen)


def _replay_site_ranks(inv: Inventory, rows: Sequence[Row], pos: IntArray, y: FloatArray) -> int:
    """Spearman contrast against A_32 on finite AbundancePCA rows of sites with at least min_size rows."""
    ok = np.isfinite(y)
    reference = _col(rows, "S_A_32_bidir")[ok]
    checked = 0
    for arm, size in product(_RANK_ARMS, _MIN_SIZES):
        label = f"{arm} min_size {size}"
        spec = _unique(inv, "site_ranks", label, arm=arm, min_size=str(size))
        found = rank_shift(pos[ok], y[ok], reference, _col(rows, f"S_{arm}_bidir")[ok], min_size=size)
        got = (found.n, found.sites, found.global_rho, found.means_rho, found.pooled_centered_rho)
        _match(f"site_ranks {label}", got, spec, _RANK_FIELDS)
        checked += 1
    return checked


def verify_variants(inv: Inventory, variants: Path | InputTable) -> VariantChecks:
    """Recompute archived fits, drift, shortlists, paired endpoints and site ranks from the scores."""
    rows = inv.read_csv("precision_scores", variants).rows
    names = (
        "regressions", "drift", "selection",
        "precision_utility", "fidelity", "site_ranks", "selection_support",
    )
    counts = tuple(len(inv.tables[name]) for name in names)
    if counts != (_FITS, _DRIFT, _SELECTION, _UTILITY, _FIDELITY, _RANKS, _SUPPORT):
        raise ValueError("unexpected specification count")
    ids = [r["variant_id"] for r in rows]
    pos = _positions(rows, ids)
    y = _col(rows, _ABUNDANCE)
    ok = np.isfinite(y)
    if ok.sum() != _FINITE or len(np.unique(pos[ok])) != _FINITE_SITES:
        raise ValueError("unexpected finite AbundancePCA support")
    index = _common_index(rows, ids, pos, y)
    fits, drift = _replay_fits(inv, rows, pos, y)
    selection = _replay_selection(inv, rows, ids, pos, index)
    paired = _replay_endpoints(inv, rows, pos)
    site_ranks = _replay_site_ranks(inv, rows, pos, y)
    return VariantChecks(fits, drift, selection, paired, site_ranks, _assay_selection(inv, rows, ids, pos))
