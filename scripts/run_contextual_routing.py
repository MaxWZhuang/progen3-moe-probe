"""Reproduce contextual-routing summaries from frozen aggregates and pinned inputs on local CPU."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from progen3_moe import artifacts
from progen3_moe.analysis.contextual import exact_preference, window
from progen3_moe.metrics import pair_summary, utility
from progen3_moe.model import Config, ProGen3
from progen3_moe.replay import band_effects
from progen3_moe.reports import Inventory, read_inventory
from progen3_moe.resampling import draw_sites
from progen3_moe.types import Interval, PairSummary

_INDEX_SHA256 = "ecc835db4672e1ab4759b62b2e60a3fb3caa2c08ee01555239454f226204d36c"
_SITES = 167
_BOOT_SMALL = 1000
_BOOT_LARGE = 5000

_INTERVAL_FLOATS = (("estimate", "estimate"), ("low", "ci_low"), ("high", "ci_high"), ("se", "se"))
_INTERVAL_COUNTS = (("n_boot", "n_boot"), ("valid", "n_valid_draws"), ("degenerate", "n_degenerate_draws"))
_MEASURES = ("u", "u_pair_pooled", "equal_site_defined", "pair_weighted", "filtered_ge_min_pairs")
_ATTRS = ("utility", "pooled", "equal_site_defined", "pair_weighted", "filtered_ge_min_pairs")
_SITE_ARRAYS = ("positions", "tables", "snr_pairs", "snr_twice_delta")
_BOOTSTRAP = (("u_se_1000", "se"), ("u_se_5000", "se"), ("u_ci_low_5000", "ci_low"), ("u_ci_high_5000", "ci_high"))

_Out = Mapping[str, "_Out | float | int | str"]


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _number(text: str) -> float:
    return math.nan if text.strip() == "" else float(text)


def _column(rows: Sequence[Mapping[str, str]], name: str) -> NDArray[np.float64]:
    return np.array([_number(row[name]) for row in rows], dtype=np.float64)


def _fixture_paths(root: Path) -> tuple[Path, Path, Path]:
    """Verify the index digest, then each listed file digest; return sites, permutation, draws."""
    index = root / "index.json"
    _require(artifacts.sha256(index) == _INDEX_SHA256, "fixture index digest mismatch")
    files = json.loads(index.read_text(encoding="utf-8"))["files"]
    paths = tuple(root / name for name in ("sites.json", "permutation.json", "draws_167.npy"))
    for path in paths:
        _require(artifacts.sha256(path) == files[path.name], f"fixture digest mismatch: {path.name}")
    return paths[0], paths[1], paths[2]


def _summary(sites: Path) -> PairSummary:
    """Per-site tables from the aggregate rows: position, 3 x 3 credits, SNR pairs, twice delta."""
    rows = np.asarray(json.loads(sites.read_text(encoding="utf-8"))["rows"], dtype=np.float64)
    return PairSummary(
        rows[:, 0].astype(np.int64),
        rows[:, 2:11].astype(np.int64).reshape(-1, 3, 3),
        rows[:, 12].astype(np.int64),
        rows[:, 13].astype(np.int64),
    )


def _check_interval(inventory: Inventory, group: str, measure: str, n_boot: int, iv: Interval) -> None:
    """Estimate, CI endpoints and SE bitwise equal to the stored row; replicate counts exact."""
    row = inventory.one("utility", group=group, measure=measure, draw_sites=str(_SITES), n_boot=str(n_boot))
    floats_equal = all(float(row[col]).hex() == float(getattr(iv, attr)).hex() for col, attr in _INTERVAL_FLOATS)
    counts_equal = all(int(row[col]) == int(getattr(iv, attr)) for col, attr in _INTERVAL_COUNTS)
    _require(floats_equal and counts_equal, f"utility row differs: {group}/{measure}/{n_boot}")


def _check_draws(path: Path, small: NDArray[np.uint16], large: NDArray[np.uint16]) -> None:
    frozen = np.load(path, allow_pickle=False)
    _require(frozen.dtype == np.uint16 and frozen.shape == (_BOOT_LARGE, _SITES), "frozen draws have wrong type or shape")
    _require(np.array_equal(frozen, large), "frozen draws differ from the 5000-row stream")
    _require(np.array_equal(frozen[:_BOOT_SMALL], small), "frozen draws differ from the 1000-row stream")


def _check_transitions(inventory: Inventory, pooled: NDArray[np.int64]) -> Mapping[str, int]:
    """Pooled (replay, native) table in C order equals the stored nine-row table."""
    rows = inventory.tables["transitions"]
    _require(len(rows) == 9, "transitions table must have nine rows")
    credit = np.array([0.0, 0.5, 1.0])
    counts = np.array([int(row["pairs"]) for row in rows], dtype=np.int64)
    _require(
        np.array_equal(_column(rows, "replay_credit"), np.repeat(credit, 3))
        and np.array_equal(_column(rows, "native_credit"), np.tile(credit, 3))
        and np.array_equal(counts, pooled.reshape(9)),
        "pooled transitions differ",
    )
    return {f"replay{i}_native{j}": int(pooled[i, j]) for i in range(3) for j in range(3)}


def _check_preferences(inventory: Inventory, path: Path) -> Mapping[str, float | int]:
    """Exact label-permutation statistics of nine cases equal the stored preference rows."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    outcome = np.asarray(payload["outcome"], dtype=np.float64)
    _require(len(payload["cases"]) == 9, "permutation file must hold nine cases")
    out: dict[str, float | int] = {}
    for case in payload["cases"]:
        arm, direction = str(case["arm"]), str(case["direction"])
        pref = exact_preference(outcome, np.asarray(case["score"], dtype=np.float64))
        row = inventory.one("preference", score=arm, direction=direction)
        got = (pref.W, pref.W_p_two_sided, pref.rho, pref.rho_p_two_sided, pref.auroc, pref.auroc_p_two_sided)
        want = tuple(float(row[k]) for k in ("W", "W_p", "rho", "rho_p", "auroc", "auroc_p"))
        _require(pref.n_distinct_labelings == 17160 and pref.n_splits == 715, f"labeling counts differ: {arm}/{direction}")
        _require(got == want, f"preference differs: {arm}/{direction}")
        out[f"{arm}_{direction}_W"] = float(pref.W)
        out[f"{arm}_{direction}_W_p"] = float(pref.W_p_two_sided)
    return out


def _windows() -> Mapping[str, int]:
    spans = {
        "forward": window("fwd"),
        "reverse": window("rev"),
        "blind_forward": window("fwd", blind=True),
        "blind_reverse": window("rev", blind=True),
    }
    out = {f"{name}_{end}": int(span[i]) for name, span in spans.items() for end, i in (("first", 0), ("last", -1))}
    out["outer_first"] = int(spans["reverse"][-1])
    out["outer_last"] = int(spans["forward"][-1])
    return out


def _check_variants(inventory: Inventory, path: Path, summary: PairSummary) -> Mapping[str, int]:
    """Rebuild the pair summary from the score table; all four site arrays must match exactly."""
    rows = inventory.read_csv("context_scores", path).rows
    y = _column(rows, "abundance_y")
    mask = np.isfinite(y)
    pos = _column(rows, "pos_real")[mask]
    _require(bool(np.all(pos == np.floor(pos))), "pos_real must be integral")
    rebuilt = pair_summary(
        pos.astype(np.int64),
        y[mask],
        _column(rows, "S_C_bidir")[mask],
        _column(rows, "S_D_bidir")[mask],
        _column(rows, "abundance_sigma")[mask],
    )
    same = all(np.array_equal(getattr(rebuilt, f), getattr(summary, f)) for f in _SITE_ARRAYS)
    _require(same, "rebuilt pair summary differs from the site arrays")
    return {"rows": len(rows), "finite": int(mask.sum())}


def _check_donors(inventory: Inventory, path: Path) -> Mapping[str, int]:
    rows = inventory.read_csv("donor_scores", path).rows
    _require(len(rows) == 200, "donor table must have 200 observations")
    pos = _column(rows, "pos_real")
    for arm in ("arm1", "arm2"):
        _require(all(r[f"{arm}_donor_id"] != r["variant_id"] for r in rows), f"{arm} donor equals variant")
        _require(np.array_equal(_column(rows, f"{arm}_dd_pos_real"), pos), f"{arm} donor position differs")
    _require(all(r["arm2_non_wt_floor_relaxed"] == "False" for r in rows), "relaxed floor present in arm2")
    _require(bool(np.all(_column(rows, "arm2_arm2_n_floor_eligible") > 0)), "arm2 eligible count not positive")
    return {"observations": len(rows)}


def _self_check() -> Mapping[str, float]:
    """Band effects vanish for donor equal to observed; telescope closes when only site 6 differs."""
    torch.manual_seed(0)
    model = ProGen3(Config(hidden_size=16, intermediate_size=32, layers=17, heads=2))
    seq = "ACDEFGHIKLMNPQ"
    with torch.no_grad():
        fwd = band_effects(model, seq, seq, 6, "fwd")
        rev = band_effects(model, seq, seq, 6, "rev")
        toy = band_effects(model, seq, seq[:5] + "W" + seq[6:], 6, "fwd")
    identity = max(abs(v) for b in (fwd, rev) for v in (b.early, b.middle, b.late, b.cumulative, b.total))
    _require(identity == 0.0, "self identity is not exactly zero")
    _require(all(math.isfinite(v) for v in (toy.early, toy.middle, toy.late, toy.cumulative, toy.total)), "toy bands not finite")
    _require(toy.closure < 1e-12, "toy telescope does not close")
    return {"self_identity_max_abs": float(identity), "toy_closure": float(toy.closure), "toy_total": float(toy.total)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reproduce contextual-routing summaries from frozen aggregates.")
    parser.add_argument(
        "--results", type=Path, default=Path("results"), help="directory of pinned aggregate results"
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path("tests/fixtures"),
        help="directory of frozen site summaries and bootstrap draws",
    )
    parser.add_argument(
        "--variants", type=Path, default=None, help="contextual scores used to rebuild site pair summaries"
    )
    parser.add_argument("--donors", type=Path, default=None, help="check same-site donor structure")
    parser.add_argument("--self-check", action="store_true", help="synthetic FP32 CPU example")
    args = parser.parse_args(argv)
    variants: Path | None = args.variants
    donors: Path | None = args.donors
    run_self_check: bool = args.self_check
    inventory = read_inventory(args.results)
    sites_path, permutation_path, draws_path = _fixture_paths(args.fixtures)
    summary = _summary(sites_path)
    _require(summary.positions.shape[0] == _SITES, "expected 167 sites before resampling")
    small = draw_sites(_SITES, _BOOT_SMALL)
    large = draw_sites(_SITES, _BOOT_LARGE)
    _check_draws(draws_path, small, large)
    u1 = utility(summary, small)
    u5 = utility(summary, large)
    for u in (u1, u5):
        _require((u.defined, u.pairs_snr, u.qualifying) == (166, 9200, 147), "SNR site or pair counts differ")
    for measure, attr, group in zip(_MEASURES, _ATTRS, ("abundance",) * 2 + ("high_snr",) * 3, strict=True):
        _check_interval(inventory, group, measure, _BOOT_SMALL, getattr(u1, attr))
    _check_interval(inventory, "abundance", "u", _BOOT_LARGE, u5.utility)

    scopes = dict.fromkeys(("variants", "donors", "self_check"), "not_requested")
    scopes["aggregate_replay"] = "frozen_site_summaries_and_shared_draws"
    scopes["bootstrap_large"] = "equal_site_u_only"
    scopes["metrics_beyond_listed"] = "not_recomputed"
    report: dict[str, _Out | str] = {
        "hardware_verification": inventory.hardware_verification,
        "scientific_review": inventory.scientific_review,
        "sites": {
            "total": int(summary.positions.shape[0]),
            "defined_snr": u1.defined,
            "qualifying": u1.qualifying,
            "snr_pairs": u1.pairs_snr,
        },
        "estimates": {m: float(getattr(u1, a).estimate) for m, a in zip(_MEASURES, _ATTRS, strict=True)},
        "bootstrap": {
            **{k: float(getattr((u1 if k.endswith("1000") else u5).utility, a)) for k, a in _BOOTSTRAP},
            "u_valid_5000": u5.utility.n_valid_draws,
        },
        "pooled_transitions": _check_transitions(inventory, u1.transitions),
        "permutations": _check_preferences(inventory, permutation_path),
        "windows": _windows(),
    }
    if variants is not None:
        report["variants"] = _check_variants(inventory, variants, summary)
        scopes["variants"] = "pair_summary_rebuilt_exact"
    if donors is not None:
        report["donors"] = _check_donors(inventory, donors)
        scopes["donors"] = "structural_checks_only"
    if run_self_check:
        report["self_check"] = _self_check()
        scopes["self_check"] = "synthetic_cpu_fp32_17_layer"
    report["evidence_scopes"] = scopes
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
