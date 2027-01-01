"""Retrospective replay of archived precision-study aggregates from pinned inputs."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
from numpy.typing import NDArray

from progen3_moe.analysis.captures import CaptureFiles, verify_captures
from progen3_moe.analysis.slots import RouteFiles, TargetFiles, verify_slots
from progen3_moe.analysis.variant_replay import verify_variants
from progen3_moe.diagnostics import precision_paths, prefix_control
from progen3_moe.model import Config, ProGen3
from progen3_moe.reports import Inventory, Row, read_inventory
from progen3_moe.scoring import score
from progen3_moe.types import Direction

_Recomputed = dict[str, int | dict[str, float | int]]

_SELECTION, _FACTORIAL = 15, 18
_DELTAS = ("delta_rho_within", "delta_rho_global")
_SEQUENCE, _SITE, _COORDS = "ACDEFGHIKLMN", 5, ((0, 3), (1, 4))


@dataclass(frozen=True, slots=True)
class _Bounds:
    name: str
    estimate: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class _Fact:
    name: str
    value: bool | int | float | None


@dataclass(frozen=True, slots=True)
class _Report:
    archived_estimates: tuple[_Bounds, ...]
    archived_facts: tuple[_Fact, ...]
    recomputed: _Recomputed
    self_check: tuple[_Fact, ...]
    hardware_verification: str
    scientific_review: str
    source_reviews: dict[str, str]
    numerical_capture: str = "complete"
    evidence_scopes: tuple[str, ...] = (
        "archived:digest_chained_tables",
        "recomputed:pinned_inputs_when_requested",
        "synthetic:self_check_when_requested",
    )


def _bounds(name: str, row: Row, point: str) -> _Bounds:
    return _Bounds(name, float(row[point]), float(row["low"]), float(row["high"]))


def _excluded(rows: Sequence[Row], point: str) -> NDArray[np.bool_]:
    """True where the archived point value lies strictly outside its dedup_low..dedup_high interval."""
    columns = (point, "dedup_low", "dedup_high")
    value, low, high = np.array([[float(r[c]) for c in columns] for r in rows], dtype=np.float64).T
    return np.asarray((value < low) | (value > high), dtype=np.bool_)


def _flag(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"unexpected archived flag {value!r}")
    return value == "True"


def _denominators(rows: Sequence[Row]) -> tuple[_Fact, ...]:
    keys = ("panel", "direction", "units", "weights")
    facts = tuple(
        _Fact("denominator_pass/" + "/".join(r[k] for k in keys), _flag(r["denominator_pass"]))
        for r in rows
    )
    if len(facts) != _FACTORIAL or len({f.name for f in facts}) != _FACTORIAL:
        raise ValueError("denominator flags must cover each factorial row once")
    return facts


def _readings(inv: Inventory) -> tuple[tuple[_Bounds, ...], tuple[_Fact, ...]]:
    """Signed rank-correlation deltas with their denominators, top-decile AUROC and zero-flip support.

    With no zero-flip units the root-mean-square zero-flip effect is undefined and reported as null.
    """
    one = inv.one
    deltas = {
        m: one("fidelity", assay="AbundancePCA", arm="C_num", measure=m, n_boot="1000") for m in _DELTAS
    }
    top = one("position_auc", task="top_decile", feature="neg_p05")
    zero = float(one("controls", comparison="sensitivity", metric="n_zero_flip_units")["value"])
    routes = tuple(one("route_support", arm=a) for a in ("D_16", "E_fix"))
    absent = all(r["clean_targets"] == "0" and r["clean_support"] == "absent_support" for r in routes)
    if zero != 0 or not absent:
        raise ValueError("unexpected zero-flip sensitivity support")
    bounds = tuple(_bounds(f"c_num_bidir/{m}", r, "estimate") for m, r in deltas.items())
    facts = (
        *(
            _Fact(f"c_num_bidir/{m}/{c}", int(r[c]))
            for m, r in deltas.items()
            for c in ("n_eligible", "sites")
        ),
        _Fact("top_decile/neg_p05/overall", float(top["overall"])),
        _Fact("top_decile/neg_p05/site_equal", float(top["site_equal"])),
        _Fact("top_decile/neg_p05/n_matched", int(top["n_matched"])),
        _Fact("top_decile/neg_p05/sites", int(top["sites"])),
        _Fact("sensitivity/n_zero_flip_units", int(zero)),
        _Fact("sensitivity/rms_zero_flip", None),
    )
    return bounds, facts


def _archive(inv: Inventory) -> tuple[tuple[_Bounds, ...], tuple[_Fact, ...]]:
    """Archived aggregates as stored. Interval bounds are signed and never clipped or recentred."""
    one = inv.one
    odds = tuple(
        _bounds(f"odds_ratio/{k}", one("overlap", adjustment=k), "odds_ratio")
        for k in ("raw", "wt100", "mut100", "mut500")
    )
    joint = one("splines", adjustment="joint", knots="reduced")
    c_num = tuple(
        _bounds(f"c_num_bidir/{q}", one("drift", arm="C_num", direction="bidir", quantity=q), "estimate")
        for q in ("raw", "loo_total")
    )
    raf1 = tuple(
        _bounds(f"raf1_binding/{s}", one("leverage", assay="RAF1 BindingPCA", stratum=s), "delta_utility")
        for s in ("all", "without185")
    )
    full = one("splines", adjustment="joint", knots="full")
    common = inv.tables["selection"]
    support, panels = inv.tables["selection_support"], inv.tables["factorial"]
    if len(common) != _SELECTION or len(support) != 6:
        raise ValueError("unexpected selection support size")
    missed = _excluded(common, "dedup_delta")
    excluded = _excluded(support, "dedup")
    if not np.array_equal(excluded, np.array([r["excludes_point"] == "True" for r in support])):
        raise ValueError("mismatch in archived exclusion flags")
    facts = (
        _Fact("joint_full_spline/converged", full["converged"] == "True"),
        _Fact("joint_full_spline/zero_event_p75", int(full["zero_event_P75_n"])),
        _Fact("joint_full_spline/zero_event_p90", int(full["zero_event_P90_n"])),
        _Fact("intersection/total", len(common)),
        _Fact("intersection/excluding_point", int(missed.sum())),
        *(
            _Fact(f"saturation/{c}", float(one("controls", comparison=c, metric="fraction")["value"]))
            for c in ("saturation_min_zero", "saturation_min_prob_zero", "saturation_max_half")
        ),
        *_denominators(panels),
        *(
            _Fact(f"assay/{r['assay']}/{r['arm']}", bool(e))
            for r, e in zip(support, excluded, strict=True)
        ),
    )
    extra_bounds, extra_facts = _readings(inv)
    spline = _bounds("joint_reduced_spline", joint, "odds_ratio")
    return (*odds, spline, *c_num, *raf1, *extra_bounds), (*facts, *extra_facts)


def _model() -> ProGen3:
    config = Config(hidden_size=16, intermediate_size=32, layers=2, heads=2)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(2)
        return ProGen3(config, dtype=torch.float32, device="cpu")


def _self_check() -> tuple[_Fact, ...]:
    """Synthetic two-layer FP32 CPU model: eight self paths coincide and prefix control moves."""
    directions: tuple[Direction, ...] = ("fwd", "rev")
    for direction in directions:
        paths = precision_paths(_model(), _model(), _SEQUENCE, direction, synthetic=True)
        if not paths.synthetic or len(paths.scores) != 8 or paths.anchors != (2, 2, 1):
            raise ValueError("mismatch in self paths")
        if not all(torch.equal(s.ll, paths.scores[0].ll) for s in paths.scores[1:]):
            raise ValueError("mismatch in self path identity")
        model = _model()
        reference = score(model, _SEQUENCE, direction, _SITE, capture=True)
        control = prefix_control(model, _SEQUENCE, direction, _SITE, reference, coordinates=_COORDS)
        pinned = torch.equal(control.pinned.ll, control.full.ll)
        if (control.layer, control.slot) not in _COORDS or not control.change > 0.0 or not pinned:
            raise ValueError("mismatch in prefix control")
        if control.first is not None:
            raise ValueError("mismatch in prefix control first")
    scope = "synthetic_fp32_cpu_self_check"
    return (_Fact(f"{scope}/directions", 2), _Fact(f"{scope}/paths_per_direction", 8))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"), help="pinned aggregates directory")
    parser.add_argument("--variants", type=Path, default=None, help="per-variant precision score CSV")
    parser.add_argument(
        "--captures", type=Path, nargs=6, default=None,
        metavar=("REFS_JSON", "CALIB_JSON", "REF_NPZ", "CALIB_NPZ", "PREFIX_NPZ", "DENSE_NPZ"),
        help="six files in order, references and calibration panel JSON, then reference, calibration, "
        "prefix and dense NPZ (needs --variants)",
    )
    parser.add_argument(
        "--margins", type=Path, nargs=2, default=None,
        metavar=("RUN_MARG", "PAIR_MARG"),
        help="runtime and paired margin files (needs --variants)",
    )
    parser.add_argument(
        "--routes", type=Path, nargs=3, default=None,
        metavar=("WILD_RT", "BASE_RT", "RUN_RT"),
        help="wild-type, baseline and runtime routes (needs --margins)",
    )
    parser.add_argument(
        "--targets", type=Path, nargs=3, default=None,
        metavar=("BASE_LL", "PREC_LL", "EFIX_RT"),
        help="baseline and precision target log-likelihoods, then E_fix route pairs (needs --routes)",
    )
    parser.add_argument("--self-check", action="store_true", help="synthetic FP32 CPU self-check")
    args = parser.parse_args(argv)
    results: Path = args.results
    variants: Path | None = args.variants
    captures: list[Path] | None = args.captures
    margins: list[Path] | None = args.margins
    routes: list[Path] | None = args.routes
    targets: list[Path] | None = args.targets
    check: bool = args.self_check
    if variants is None and (captures or margins or routes or targets):
        raise ValueError("--captures, --margins, --routes and --targets require --variants")
    if routes is not None and margins is None:
        raise ValueError("--routes requires --margins")
    if targets is not None and routes is None:
        raise ValueError("--targets requires --routes")
    inv = read_inventory(results)
    estimates, facts = _archive(inv)
    recomputed: _Recomputed = {}
    if variants is not None:
        table = inv.read_csv("precision_scores", variants)
        checked = verify_variants(inv, table)
        recomputed.update(
            fits=checked.fits,
            drift=checked.drift,
            selection=checked.selection,
            paired=checked.paired,
            site_ranks=checked.site_ranks,
            assay_selection=checked.assay_selection,
        )
        if captures is not None:
            recomputed["captures"] = asdict(verify_captures(inv, CaptureFiles(*captures), table))
        if margins is not None:
            runtime, paired = margins
            files = RouteFiles(*routes) if routes is not None else None
            goals = TargetFiles(*targets) if targets is not None else None
            recomputed["slots"] = asdict(verify_slots(inv, table, runtime, paired, files, goals))
    report = _Report(
        archived_estimates=estimates,
        archived_facts=facts,
        recomputed=recomputed,
        self_check=_self_check() if check else (),
        hardware_verification=inv.hardware_verification,
        scientific_review=inv.scientific_review,
        source_reviews=dict(inv.reviews),
    )
    print(json.dumps(asdict(report), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
