"""Offline parity of archived baseline, fold and numerical tables against local score files."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from progen3_moe import artifacts, datasets, reports
from progen3_moe.analysis import baselines

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_PINS_SHA256 = "a886bb07440331fb5eb523dac1e9d30256d9944167e353153204a918bdcea892"
_REPO = "Profluent-Bio/progen3-339m"
_BLANK = frozenset({"", "NA", "None"})
_SCORER_TOL = 1e-5
_HIDDEN_TOL = 1e-5
_ABS_LOGIT_TOL = 5e-5
_REL_LOGIT_TOL = 1e-5
_FOLD_COUNTS = (60, 58, 2)
_KRAS = (
    ("kras_abundance", "abundance"),
    ("kras_binding", "raf1_binding"),
    ("kras_folding", "neg_ddG_f"),
    ("kras_binding_energy", "neg_ddG_b_raf1"),
)
_FOLD_ENDPOINTS = (("U_fold_n58", "V_U"), ("F_cond_folded_n31_descriptive", "F_cond"))
_COHORT_METRICS = ("n_sequences", "n_flips_all_slots", "n_post_mutation_flips", "n_post_mutation_decisions")
_BASE_COUNTS = ("n", "eligible_sites", "defined_sites", "pairs")
_BASE_FLOATS = ("within_W", "low", "high", "within_rho", "global_rho")
_FOLD_FLOATS = ("W", "W_low", "W_high", "rho", "rho_low", "rho_high")
_OPTIONS = ("weights", "kras", "gb1", "fold", "panel", "controls")


@dataclass(frozen=True, slots=True)
class _Report:
    """Checks passed and the numerical evidence they rest on."""

    verified: tuple[str, ...]
    scorer: dict[str, float]
    drifts: dict[str, float]
    determinism: dict[str, float]
    prefix: dict[str, float]
    fixed_rms: dict[str, float]
    cohorts: dict[str, int]
    evidence_scopes: dict[str, str]
    hardware_verification: str
    scientific_review: str


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _col(rows: Sequence[reports.Row], name: str) -> FloatArray:
    return np.array([np.nan if r[name] in _BLANK else float(r[name]) for r in rows], dtype=np.float64)


def _site(rows: Sequence[reports.Row], name: str) -> IntArray:
    x = _col(rows, name)
    _require(bool(np.all(np.isfinite(x) & (x == np.floor(x)))), f"{name} must be finite and integral")
    return x.astype(np.int64)


def _exact(row: reports.Row, tag: str, names: tuple[str, ...], got: tuple[int, ...]) -> None:
    for name, value in zip(names, got, strict=True):
        _require(value == int(row[name]), f"count mismatch: {tag}/{name}")


def _hex(row: reports.Row, tag: str, names: tuple[str, ...], got: tuple[float, ...]) -> None:
    for name, value in zip(names, got, strict=True):
        _require(float(value).hex() == float(row[name]).hex(), f"float mismatch: {tag}/{name}")


def _recompute(
    inv: reports.Inventory,
    dataset: str,
    site: IntArray,
    outcome: FloatArray,
    mask: NDArray[np.bool_],
    scores: tuple[tuple[str, FloatArray], ...],
) -> list[str]:
    done: list[str] = []
    for name, score in scores:
        b = baselines.evaluate(site[mask], outcome[mask], score[mask])
        row = inv.one("baselines", dataset=dataset, score=name)
        tag = f"{dataset}/{name}"
        _exact(row, tag, _BASE_COUNTS, (b.n_variants, b.k_eligible, b.k_w_defined, b.comparable_pairs))
        _hex(row, tag, _BASE_FLOATS, (b.w.estimate, b.w.ci_low, b.w.ci_high, b.rho.estimate, b.global_rho.estimate))
        done.append(f"recomputed:baseline:{tag}")
    return done


def _kras(inv: reports.Inventory, path: Path) -> list[str]:
    rows = inv.read_csv("kras_scores", path).rows
    site = _site(rows, "pos_real")
    scores = (("clm_bidir", _col(rows, "clm_bidir")), ("glm_bidir", _col(rows, "glm_bidir")))
    done: list[str] = []
    for dataset, column in _KRAS:
        y = _col(rows, column)
        done += _recompute(inv, dataset, site, y, np.isfinite(y), scores)
    neg_f, std, y = _col(rows, "neg_ddG_f"), _col(rows, "neg_ddG_b_raf1_std"), _col(rows, "neg_ddG_b_raf1")
    support = np.isfinite(neg_f) & np.isfinite(std) & (std > 0.0) & np.isfinite(y)
    folded = np.zeros(site.shape, dtype=np.bool_)
    folded[support] = datasets.well_folded(-neg_f[support], std[support])
    return done + _recompute(inv, "kras_folded", site, y, support & folded, scores)


def _gb1(inv: reports.Inventory, path: Path) -> list[str]:
    rows = inv.read_csv("gb1_scores", path).rows
    site = _site(rows, "pos_precursor")
    y = _col(rows, "dms_score")
    mask = np.isfinite(y)
    domain = (("clm_bidir", _col(rows, "clm_bidir_56aa")), ("glm_bidir", _col(rows, "glm_bidir_56aa")))
    precursor = (("clm_bidir", _col(rows, "clm_bidir_448aa")),)
    done = _recompute(inv, "gb1_domain", site, y, mask, domain)
    return done + _recompute(inv, "gb1_precursor", site, y, mask, precursor)


def _fold(inv: reports.Inventory, path: Path) -> list[str]:
    scan = [r for r in inv.read_csv("fold_scores", path).rows if r["row_kind"] == "scan"]
    first = np.unique(np.array([r["sequence_56aa"] for r in scan]), return_index=True)[1]
    first.sort()
    _require(first.size == _FOLD_COUNTS[1], "expected 58 unique scan sequences")
    rows = [scan[i] for i in first]
    subpanel = np.array([r["subpanel"] for r in rows])
    ll = _col(rows, "ll_bidir_56aa")
    done: list[str] = []
    for endpoint, column in _FOLD_ENDPOINTS:
        y = _col(rows, column)
        m = np.isfinite(y) & np.isfinite(ll)
        _require(bool(m.any()), f"empty support: {endpoint}")
        strata = np.unique(subpanel[m], return_inverse=True)[1].astype(np.int64)
        s = baselines.pooled(strata, y[m], ll[m])
        row = inv.one("fold_panel", endpoint=endpoint, direction="bidir")
        _exact(row, endpoint, ("n", "pairs"), (int(m.sum()), s.comparable_pairs))
        est = (s.w.estimate, s.w.ci_low, s.w.ci_high, s.rho.estimate, s.rho.ci_low, s.rho.ci_high)
        _hex(row, endpoint, _FOLD_FLOATS, est)
        done.append(f"recomputed:fold:{endpoint}")
    return done


def _value(inv: reports.Inventory, comparison: str, metric: str) -> float:
    return float(inv.one("numerics", comparison=comparison, metric=metric)["value"])


def _count(inv: reports.Inventory, comparison: str, metric: str) -> int:
    return int(inv.one("numerics", comparison=comparison, metric=metric)["value"])


def _archived(inv: reports.Inventory) -> _Report:
    scorer = {m: _value(inv, "scorer", m) for m in ("sum_max_abs", "mean_max_abs")}
    _require(max(scorer.values()) < _SCORER_TOL, "scorer max abs error exceeds 1e-5")
    drifts = {m: _value(inv, "scorer", m) for m in ("default_vs_math", "reduction", "synthetic_reduction")}
    determinism: dict[str, float] = {}
    for run in ("single_process_fp32_run1_vs_run2", "two_process_fp32"):
        delta, flips = _value(inv, run, "max_abs_ll_diff"), _count(inv, run, "route_flips")
        _require(delta == 0.0 and flips == 0, f"repeat run not identical: {run}")
        determinism[f"{run}/max_abs_ll_diff"] = delta
        determinism[f"{run}/route_flips"] = float(flips)
    prefix: dict[str, float] = {}
    for dtype in ("fp32", "bf16"):
        for kind in ("fixed", "dynamic"):
            for direction in ("fwd", "rev"):
                name = f"prefix_{dtype}_{kind}"
                got = _value(inv, name, f"{direction}_max_abs")
                _require(kind != "fixed" or got == 0.0, f"fixed prefix error nonzero: {name}/{direction}")
                prefix[f"{name}/{direction}"] = got
    rms = {m: _value(inv, "fixed_rms", m) for m in ("max_hidden_state_diff", "max_abs_logit_diff", "max_rel_logit_diff")}
    _require(rms["max_hidden_state_diff"] < _HIDDEN_TOL, "fixed RMS hidden state drift")
    _require(rms["max_abs_logit_diff"] < _ABS_LOGIT_TOL, "fixed RMS absolute logit drift")
    _require(rms["max_rel_logit_diff"] < _REL_LOGIT_TOL, "fixed RMS relative logit drift")
    cohorts = {f"{b}/{m}": _count(inv, b, m) for b in ("fixed_bucket_m", "dynamic_bucket") for m in _COHORT_METRICS}
    scopes = {
        "file_verification": "pin file digest; member file size and sha256 only when weights are supplied",
        "archived_values": "tabulated numerics read after the digest chain; thresholds applied, nothing re-run",
        "recomputation": "supplied score tables only; absent inputs carry no recomputation claim",
        "determinism": "single_process_fp32 and two_process_fp32 repeats only; batching is not covered",
    }
    return _Report(
        ("archived:scorer", "archived:determinism", "archived:prefix_fixed_zero", "archived:fixed_rms"),
        scorer, drifts, determinism, prefix, rms, cohorts, scopes,
        inv.hardware_verification, inv.scientific_review,
    )


_SCORE_RUNNERS = (("kras", _kras), ("gb1", _gb1), ("fold", _fold))


def main(argv: Sequence[str] | None = None) -> int:
    """Run offline parity checks and print one JSON report."""
    parser = argparse.ArgumentParser(description="Offline parity of archived tables and local score files.")
    option_help = {
        "weights": "check file hashes in the local model directory",
        "kras": "local KRAS score CSV file",
        "gb1": "local GB1 score CSV file",
        "fold": "local fold score CSV file",
        "panel": "fold panel CSV paired with --controls",
        "controls": "separate 45Y controls CSV paired with --panel",
    }
    parser.add_argument("--results", type=Path, default=Path("results"), help="pinned aggregates directory")
    parser.add_argument(
        "--pins",
        type=Path,
        default=Path("configs/progen3_339m_pins.json"),
        help="JSON file of model identity and file digests",
    )
    for option in _OPTIONS:
        parser.add_argument(f"--{option}", type=Path, help=option_help[option])
    args = parser.parse_args(argv)
    _require((args.panel is None) == (args.controls is None), "--panel and --controls must be given together")
    _require(artifacts.sha256(args.pins) == _PINS_SHA256, "pin file digest mismatch")
    pins = artifacts.read_pins(args.pins)
    _require(pins.repo == _REPO, "model id mismatch")
    inv = reports.read_inventory(args.results)
    report = _archived(inv)
    done = ["file:pins_digest_and_model_id", *report.verified]
    if args.weights is not None:
        _require(len(pins.files) == 3, "expected three pinned member files")
        for pin in pins.files:
            artifacts.verify_file(args.weights, pin)
        done += [f"file:weights:{pin.path}" for pin in pins.files]
    for option, run in _SCORE_RUNNERS:
        path: Path | None = getattr(args, option)
        if path is not None:
            done += run(inv, path)
    if args.panel is not None:
        panel = inv.read_csv("fold_panel", args.panel)
        controls = inv.read_csv("fold_controls", args.controls)
        fold = datasets.read_folds(panel, controls)
        _require((len(fold.rows), len(fold.unique), len(fold.controls)) == _FOLD_COUNTS, "expected 60/58/2 fold rows")
        done.append("file:fold_panel_60_58_2")
    print(json.dumps(asdict(replace(report, verified=tuple(done))), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
