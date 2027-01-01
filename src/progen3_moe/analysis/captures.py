"""Retrospective aggregate verification of the pinned capture archives."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from progen3_moe.datasets import read_references, validate_references
from progen3_moe.reports import InputTable, Inventory, Row

from ..metrics import pair_summary, utility
from ..resampling import draw_sites, weighted_spearman
from ..types import ARM_ORDER
from .controls import (
    Prefix,
    PrefixDiagnostics,
    dense_contrasts,
    prefix_diagnostics,
    regional_contrasts,
    score_agreement,
)
from .precision import decompose, shift

_F = NDArray[np.float64]
_I = NDArray[np.int64]
_Arrays = dict[str, NDArray[np.generic]]
_Entries = list[dict[str, str | int]]

_PREFIX = (("D_16", "C_num", True), ("D_prefix", "C_num", False))
_PREFIX_E = (("E_fix", "C_num_fp32w", True), ("E_prefix", "C_num_fp32w", False))
_DENSE = ("A_32", "C_ctx_32", "C_ctx_fixedW_32", "D_16", "C_ctx_16", "C_ctx_fixedW_16")
_ASSAYS = ("AbundancePCA", "RAF1_BindingPCA", "MoCHI_ddG_f", "RAF1_ddG_b")
_WEIGHTS = ("recipient", "donor")
_DIRECTIONS = ("fwd", "rev", "bidir")
_BLANK = ("low", "high", "positive", "negative", "zero")
_CURVES = ("0", "0.01", "0.05", "suffix_positive")
_AUC_COLUMNS = ("auc_gt_0", "auc_gt_001", "auc_gt_005", "auc_suffix_positive")


@dataclass(frozen=True, slots=True)
class CaptureFiles:
    """Pinned input files, one per digest key."""

    references: Path
    calibration_panel: Path
    reference_arrays: Path
    calibration_arrays: Path
    prefix_arrays: Path
    dense_arrays: Path


@dataclass(frozen=True, slots=True)
class Confirmation:
    """Verified group and row counts, largest telescoping residual and largest panel identities."""

    factorials: int
    prefix_groups: int
    dense_groups: int
    max_closure: float
    max_pair: float
    max_to_wt: float
    weight_shifts: int = 0
    dense_estimates: int = 0
    dense_support: int = 0

    def __post_init__(self) -> None:
        if min(self.factorials, self.prefix_groups, self.dense_groups) < 1:
            raise ValueError("group counts must be positive")
        if min(self.weight_shifts, self.dense_estimates, self.dense_support) < 0:
            raise ValueError("row counts must be nonnegative")
        if not all(math.isfinite(x) and x >= 0.0 for x in (self.max_closure, self.max_pair, self.max_to_wt)):
            raise ValueError("maxima must be finite and nonnegative")


def _match(row: Mapping[str, str], **values: float) -> None:
    """Require float.hex of each table cell to equal that of the recomputed value; counts are exact."""
    for column, value in values.items():
        if float(row[column]).hex() != float(value).hex():
            raise ValueError(f"column {column!r} differs")


def _load(path: Path) -> _Arrays:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _array(arrays: _Arrays, key: str) -> NDArray[np.generic]:
    if key not in arrays:
        raise ValueError(f"missing array {key!r}")
    return arrays[key]


def _f64(arrays: _Arrays, key: str, shape: tuple[int, ...]) -> _F:
    value = _array(arrays, key)
    if value.dtype != np.float64 or value.shape != shape:
        raise ValueError(f"{key!r} must be float64 with shape {shape}")
    return value.astype(np.float64, copy=False)


def _idx(arrays: _Arrays, key: str) -> NDArray[np.uint8]:
    value = _array(arrays, key)
    if value.dtype != np.uint8 or value.ndim != 5 or value.shape[1:] != (2, 17, 192, 2):
        raise ValueError(f"{key!r} must be a uint8 array with trailing shape (2, 17, 192, 2)")
    return value.astype(np.uint8, copy=False)


def _margin(arrays: _Arrays, arm: str, start: int) -> NDArray[np.float32]:
    value = _array(arrays, f"{arm}_margin")
    if value.dtype != np.float32 or value.shape != (200 + start, 2, 17, 192):
        raise ValueError(f"{arm}_margin must be float32 with shape ({200 + start}, 2, 17, 192)")
    return value[start:].astype(np.float32, copy=False)


def _cube(arrays: _Arrays, arms: tuple[str, ...], rows: int) -> _F:
    return np.stack([_f64(arrays, f"{arm}_total", (rows, 2)) for arm in arms], axis=-1)


def _means(arrays: _Arrays, arms: tuple[str, ...], rows: int) -> _F:
    return np.asarray(_cube(arrays, arms, rows).mean(axis=1), dtype=np.float64)


def _directions(cube: _F) -> dict[str, _F]:
    """Slices 0 and 1 of axis 1 of a (n, 2, k) cube and their mean, keyed as in the tables."""
    both = np.asarray(cube.mean(axis=1), dtype=np.float64)
    return {"fwd": cube[:, 0, :], "rev": cube[:, 1, :], "bidir": both}


def _doc(path: Path) -> dict[str, str | _Entries]:
    with path.open(encoding="utf-8") as handle:
        doc: dict[str, str | _Entries] = json.load(handle)
    return doc


def _entries(path: Path, key: str) -> _Entries:
    value = _doc(path)[key]
    if isinstance(value, str):
        raise TypeError(f"{key!r} must be a list")
    return value


def _pos(entries: _Entries) -> _I:
    return np.array([int(entry["pos"]) for entry in entries], dtype=np.int64)


def _factorial(
    inv: Inventory, panel: str, direction: str, units: str, weights: str, ll: _F, site: _I
) -> float:
    """Compare one factorial row with decompose; return its telescoping residual."""
    got = decompose(ll, site, draw_sites(int(np.unique(site).size)), donor=weights == "donor")
    row = inv.one("factorial", panel=panel, direction=direction, units=units, weights=weights, sign="NLL")
    t = got.terms
    _match(row, n=ll.shape[0], total=t["excess_total"].estimate, total_low=t["excess_total"].ci_low)
    _match(row, total_high=t["excess_total"].ci_high, compute=t["excess_compute"].estimate)
    _match(row, route_forward=t["route_fwd"].estimate, route_pure=t["route_pure"].estimate)
    _match(row, interaction=t["interaction_nll"].estimate, raw_ratio=got.ratio.estimate)
    if row["denominator_pass"] != str(got.interpretable):
        raise ValueError("column 'denominator_pass' differs")
    if got.interpretable:
        _match(row, guarded_ratio=got.ratio.estimate)
    elif row["guarded_ratio"]:
        raise ValueError("column 'guarded_ratio' must be empty")
    return got.max_closure


def _shift_row(row: Mapping[str, str], delta: _F, site: _I) -> None:
    got = shift(delta, site, draw_sites(int(np.unique(site).size)))
    _match(row, estimate=got.estimate, low=got.lo, high=got.hi)
    _match(row, positive=got.positive, negative=got.negative, zero=got.zero)


def _variant_rows(rows: tuple[Row, ...], ids: list[str]) -> list[Row]:
    wanted = set(ids)
    found = {row["variant_id"]: row for row in rows if row["variant_id"] in wanted}
    if len(found) != len(wanted):
        raise ValueError("variant table lacks requested identifiers")
    return [found[i] for i in ids]


def _complete(inv: Inventory, name: str, count: int) -> None:
    """Require table ``name`` to hold exactly ``count`` rows, so none is missing or extra."""
    if len(inv.tables[name]) != count:
        raise ValueError(f"table {name!r} must hold exactly {count} rows")


def _prefix_row(row: Mapping[str, str], got: Prefix) -> None:
    """Match a prefix summary to its table row; counts are exact."""
    _match(row, n=got.n, sites=got.supported_sites, net=got.net, gross=got.gross)
    _match(row, cancellation=got.cancellation.estimate, low=got.cancellation.lo, high=got.cancellation.hi)


def _diagnostic_rows(inv: Inventory, arm: str, events: str, got: PrefixDiagnostics) -> None:
    """Match pooled curves and the six strata to their rows; unsupported curves and absent keys raise."""
    keys = _CURVES if events == "first" else _CURVES[:3]
    if set(got.curves) != set(keys) or len(got.strata) != 6:
        raise ValueError("pooled curves or strata are incomplete")
    for key, curve in got.curves.items():
        if curve.auroc is None or curve.average_precision is None:
            raise ValueError(f"curve {key!r} is unsupported")
        row = inv.one("prefix_harm", arm=arm, events=events, threshold=key)
        a, p = curve.auroc, curve.average_precision
        _match(row, positive=curve.positive, negative=curve.negative, levels=curve.levels)
        _match(row, auroc=a.estimate, lo=a.lo, hi=a.hi, pr_auc=p.estimate, pr_low=p.lo, pr_high=p.hi)
    for name, stratum in got.strata.items():
        row = inv.one("prefix_strata", arm=arm, events=events, stratum=name)
        _prefix_row(row, stratum.summary)
        if set(stratum.aurocs) != set(keys):
            raise ValueError(f"stratum {name!r} has unexpected ranking keys")
        for key, column in zip(_CURVES, _AUC_COLUMNS, strict=True):
            if key in keys and (auc := stratum.aurocs[key]) is not None:
                _match(row, **{column: auc})
            elif row[column] != ("insufficient" if key in keys else "not_defined"):
                raise ValueError(f"stratum {name!r} column {column!r} differs")


def _pair_rows(inv: Inventory, assay: str, positions: _I, raw: _I, high_snr: _I) -> int:
    """Match per-site pair counts, listed in first-appearance order, to the assay rows by position."""
    rows = [row for row in inv.tables["dense_pairs"] if row["assay"] == assay]
    want = np.column_stack([positions, raw, high_snr]).astype(np.float64)
    got = np.array([[float(row[c]) for c in ("position", "raw", "high_snr")] for row in rows])
    if got.shape != want.shape:
        raise ValueError(f"dense_pairs rows are missing or extra for assay {assay!r}")
    if not np.array_equal(got[np.argsort(got[:, 0])], want[np.argsort(want[:, 0])]):
        raise ValueError(f"dense_pairs counts differ for assay {assay!r}")
    return len(rows)


def _agreement_rows(inv: Inventory, scores: _F, sites: _I) -> int:
    """Match row-mean-centred agreement between score columns i < j within each arm triple."""
    count = 0
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)):
        got = score_agreement(scores[:, i], scores[:, j], sites, centering="row_mean")
        row = inv.one("dense_agreement", contrast=f"{_DENSE[i]}-{_DENSE[j]}")
        _match(row, **{f.name: getattr(got, f.name) for f in fields(got)})
        count += 1
    return count


def _prefix_rows(inv: Inventory, cal: _Arrays, pre: _Arrays, cal_pos: _I) -> int:
    """Match prefix, harm-curve and strata rows for each arm and event rule; return the group count."""
    prefix_draws = draw_sites(int(np.unique(cal_pos).size))
    reference_idx = _idx(cal, "A_32_idx")[1:]
    prefix_groups = harm_rows = strata_rows = 0
    for arm, base, from_cal in (*_PREFIX, *_PREFIX_E):
        source, start = (cal, 1) if from_cal else (pre, 0)
        harm = (
            _f64(cal, f"{base}_ll", (201, 2, 191))[1:]
            - _f64(source, f"{arm}_ll", (200 + start, 2, 191))[start:]
        )
        indices = _idx(source, f"{arm}_idx")[start:]
        margins = _margin(source, arm, start)
        for events in ("first", "all"):
            got = prefix_diagnostics(
                indices, reference_idx, harm, cal_pos, prefix_draws, margins, first=events == "first"
            )
            _prefix_row(inv.one("prefix", arm=arm, events=events), got.pooled)
            _diagnostic_rows(inv, arm, events, got)
            harm_rows += len(got.curves)
            strata_rows += len(got.strata)
            prefix_groups += 1
    _complete(inv, "prefix", prefix_groups)
    _complete(inv, "prefix_harm", harm_rows)
    _complete(inv, "prefix_strata", strata_rows)
    return prefix_groups


def _dense_rows(
    inv: Inventory, scores: _F, table: list[Row], dense_entries: _Entries, dense_pos: _I
) -> tuple[int, int, int]:
    """Match dense site, pair, region and shortlist rows; return group, estimate and support counts."""
    dense_draws = draw_sites(int(np.unique(dense_pos).size))
    sites, first = np.unique(dense_pos, return_index=True)
    positions = sites[np.argsort(first)]
    zones = [str(dense_entries[i]["zone"]) for i in first[np.argsort(first)]]
    dense_groups = dense_estimates = dense_support = dense_regions = dense_snr = 0
    dense_agreement = _agreement_rows(inv, scores, dense_pos)
    for assay in _ASSAYS:
        y = np.array([row[f"assay_{assay}_value"] for row in table], dtype=np.float64)
        sigma = np.array([row[f"assay_{assay}_sigma"] for row in table], dtype=np.float64)
        raw = dense_contrasts(scores, dense_pos, y, sigma, dense_draws, high_snr=False)
        snr = dense_contrasts(scores, dense_pos, y, sigma, dense_draws, high_snr=True)
        for label, comparison in (("raw", raw), ("high_snr", snr)):
            for term, e in comparison.estimates.items():
                row = inv.one("dense_sites", assay=assay, pairs=label, contrast=term)
                _match(row, sites=int(np.count_nonzero(comparison.pairs)), undefined_draws=e.undefined)
                _match(row, estimate=e.estimate, low=e.lo, high=e.hi)
                dense_estimates += 1
            dense_groups += 1
        dense_support += _pair_rows(inv, assay, positions, raw.pairs, snr.pairs)
        for term, r in regional_contrasts(raw, positions, zones, dense_draws).items():
            row = inv.one("dense_regions", assay=assay, contrast=term)
            w = r.weighted
            _match(row, switch=r.switch, other_G=r.other_g, HVR=r.hvr, weighted=w.estimate)
            _match(row, low=w.lo, high=w.hi, valid=w.valid, undefined=w.undefined)
            dense_regions += 1
        for base_idx, other_idx in ((0, 1), (0, 2), (3, 4), (3, 5)):
            ps = pair_summary(dense_pos, y, scores[:, other_idx], scores[:, base_idx], sigma)
            obj = utility(ps, dense_draws)
            estimators = (
                ("equal_site_defined", obj.equal_site_defined, 1),
                ("pair_weighted", obj.pair_weighted, 1),
                ("filtered_ge_min_pairs", obj.filtered_ge_min_pairs, 10),
            )
            for label, iv, floor in estimators:
                kept = ps.snr_pairs[ps.snr_pairs >= floor]
                row = inv.one("dense_snr", assay=assay, arm=_DENSE[other_idx], estimator=label)
                _match(row, sites=len(kept), pairs=int(kept.sum()), estimate=iv.estimate)
                _match(row, low=iv.ci_low, high=iv.ci_high)
                _match(row, valid=iv.n_valid_draws, undefined=iv.n_degenerate_draws)
                dense_snr += 1
    _complete(inv, "dense_sites", dense_estimates)
    _complete(inv, "dense_pairs", dense_support)
    for name, checked, expected in (
        ("dense_agreement", dense_agreement, 6),
        ("dense_regions", dense_regions, 60),
        ("dense_snr", dense_snr, 48),
    ):
        if checked != expected:
            raise ValueError(f"{name!r} must verify exactly {expected} rows")
        _complete(inv, name, checked)
    return dense_groups, dense_estimates, dense_support


def verify_captures(inv: Inventory, files: CaptureFiles, variants: Path | InputTable) -> Confirmation:
    """Recompute factorial, shift, prefix and dense rows from pinned arrays; require exact agreement."""
    for field in fields(files):
        inv.check_input(field.name, getattr(files, field.name))
    variant_table = inv.read_csv("precision_scores", variants)
    wt = _doc(files.calibration_panel)["wt"]
    if not isinstance(wt, str):
        raise TypeError("'wt' must be a string")
    references = read_references(files.references)
    within, against = validate_references(references, wt)
    lengths = np.array([len(p.sequence) for p in references], dtype=np.float64)
    ids = [str(e["id"]) for e in _entries(files.references, "proteins")]
    unit_site = np.unique(ids, return_inverse=True)[1].astype(np.int64).reshape(-1)
    if len(ids) != len(references) or not (lengths > 0).all():
        raise ValueError("reference identifiers and lengths must match the panel")

    cal_pos = _pos(_entries(files.calibration_panel, "cal_200"))
    dense_entries = _entries(files.calibration_panel, "dense")
    dense_ids, dense_pos = [str(e["id"]) for e in dense_entries], _pos(dense_entries)
    ref, cal = _load(files.reference_arrays), _load(files.calibration_arrays)
    pre, dense = _load(files.prefix_arrays), _load(files.dense_arrays)
    cube = _cube(ref, ARM_ORDER[:5], len(references))
    stored = _array(ref, "lengths")
    if stored.dtype != np.int64 or not np.array_equal(stored, lengths):
        raise ValueError("reference lengths differ from the archive")
    ref_dir, cal_dir = _directions(cube), _directions(_cube(cal, ARM_ORDER, cal_pos.size + 1))
    closures: list[float] = []
    for direction in _DIRECTIONS:
        panel, per_unit = cal_dir[direction], ref_dir[direction]
        for units, ll in (("raw", panel[1:]), ("wt_subtracted", panel[1:] - panel[0])):
            for weights in _WEIGHTS:
                closures.append(_factorial(inv, "calibration", direction, units, weights, ll, cal_pos))
        for units, ll in (("raw", per_unit), ("per_residue", per_unit / lengths[:, None])):
            closures.append(_factorial(inv, "diverse", direction, units, "recipient", ll, unit_site))
    _complete(inv, "factorial", len(closures))
    shifted = inv.tables["weight_shifts"]
    names = [r["contrast"] for r in shifted if r["direction"] == "bidir" and r["scope"] == "raw_panel"]
    if len(names) != 13 or len(set(names)) != 13:
        raise ValueError("weight_shifts must list 13 distinct contrasts")
    weight_shifts = 3 * len(_DIRECTIONS) * len(names)
    for direction in _DIRECTIONS:
        panel = cal_dir[direction]
        scopes = (("raw_panel", panel[1:]), ("wt_subtracted", panel[1:] - panel[0]))
        for name in names:
            left, right = (ARM_ORDER.index(arm) for arm in name.split("-"))
            for scope, ll in scopes:
                row = inv.one("weight_shifts", direction=direction, scope=scope, contrast=name)
                _match(row, n=ll.shape[0])
                _shift_row(row, ll[:, left] - ll[:, right], cal_pos)
            row = inv.one("weight_shifts", direction=direction, scope="wt", contrast=name)
            _match(row, n=1, estimate=panel[0, left] - panel[0, right])
            if any(row[column] for column in _BLANK):
                raise ValueError("wt rows must leave interval and sign columns blank")
    _complete(inv, "weight_shifts", weight_shifts)
    for row in inv.tables["reference_shifts"]:
        left, right = (ARM_ORDER.index(arm) for arm in row["contrast"].split("-"))
        matrix = ref_dir[row["direction"]]
        matrix = matrix / lengths[:, None] if row["units"] == "per_residue" else matrix
        delta = matrix[:, left] - matrix[:, right]
        _shift_row(row, delta, unit_site)
        ties = np.ones((1, lengths.size), dtype=np.int64)
        _match(row, abs_shift_length_rho=float(weighted_spearman(np.abs(delta), lengths, ties)[0]))
    prefix_groups = _prefix_rows(inv, cal, pre, cal_pos)
    offsets = np.repeat(_means(cal, ("A_32", "D_16"), cal_pos.size + 1)[0], 3)
    scores = _means(dense, _DENSE, len(dense_ids)) - offsets
    table = _variant_rows(variant_table.rows, dense_ids)
    dense_groups, dense_estimates, dense_support = _dense_rows(inv, scores, table, dense_entries, dense_pos)
    counts = (len(closures), prefix_groups, dense_groups, max(closures), within, against)
    return Confirmation(*counts, weight_shifts, dense_estimates, dense_support)
