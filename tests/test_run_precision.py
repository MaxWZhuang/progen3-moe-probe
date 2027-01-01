from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from progen3_moe.analysis.variant_replay import verify_variants
from progen3_moe.reports import InputTable, Inventory, read_inventory

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "run_precision_study.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(_ROOT / "src"), os.environ.get("PYTHONPATH", ""))),
        "CUDA_VISIBLE_DEVICES": "-1",
    }
    return subprocess.run(
        [sys.executable, "-B", str(_SCRIPT), *args],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )


def test_default_report_scope() -> None:
    done = _run()
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert payload["hardware_verification"] == "pending_hardware_verification"
    assert payload["numerical_capture"] == "complete"
    assert payload["scientific_review"] == "scoped_retrospective_and_diagnostic_review"
    assert payload["recomputed"] == {}
    assert payload["self_check"] == []
    assert len(payload["evidence_scopes"]) == 3
    assert str(_ROOT) not in done.stdout


def test_default_report_archived_values() -> None:
    payload = json.loads(_run().stdout)
    estimates = {e["name"]: e for e in payload["archived_estimates"]}
    assert estimates["joint_reduced_spline"]["estimate"] == 1.2035830686820046
    assert estimates["c_num_bidir/loo_total"]["low"] < 0.0 < estimates["c_num_bidir/loo_total"]["high"]
    facts = {f["name"]: f["value"] for f in payload["archived_facts"]}
    assert facts["joint_full_spline/converged"] is False
    assert facts["joint_full_spline/zero_event_p75"] == 593602
    assert facts["saturation/saturation_max_half"] == 1.0
    assert facts["intersection/total"] == 15
    assert facts["intersection/excluding_point"] == 6
    flags = {k: v for k, v in facts.items() if k.startswith("assay/")}
    assert len(flags) == 6
    assert {k for k, v in flags.items() if v} == {
        "assay/AbundancePCA/D_16",
        "assay/AbundancePCA/D_16_dyn",
        "assay/RAF1 BindingPCA/D_16",
    }


def test_report_has_only_named_fields_and_source_states() -> None:
    payload = json.loads(_run().stdout)
    assert set(payload) == {
        "archived_estimates",
        "archived_facts",
        "evidence_scopes",
        "hardware_verification",
        "numerical_capture",
        "recomputed",
        "scientific_review",
        "self_check",
        "source_reviews",
    }
    assert payload["source_reviews"] == {
        "baseline": "historical_review_pass",
        "context": "historical_review_pass",
        "fold": "historical_review_pass",
        "precision": "scoped_retrospective_pass",
        "confounds": "scoped_diagnostic_pass",
        "controls": "scoped_recovery_pass",
    }


def test_rank_correlation_deltas_keep_stored_intervals_and_denominators() -> None:
    payload = json.loads(_run().stdout)
    estimates = {e["name"]: e for e in payload["archived_estimates"]}
    facts = {f["name"]: f["value"] for f in payload["archived_facts"]}
    inv = read_inventory(_ROOT / "results")
    for measure in ("delta_rho_within", "delta_rho_global"):
        row = inv.one("fidelity", assay="AbundancePCA", arm="C_num", measure=measure, n_boot="1000")
        got = estimates[f"c_num_bidir/{measure}"]
        assert (got["estimate"], got["low"], got["high"]) == tuple(
            float(row[c]) for c in ("estimate", "low", "high")
        )
    assert estimates["c_num_bidir/delta_rho_within"]["estimate"] == -0.0032554089959403168
    assert estimates["c_num_bidir/delta_rho_within"]["estimate"] < 0.0
    assert facts["c_num_bidir/delta_rho_within/n_eligible"] == 2967
    assert facts["c_num_bidir/delta_rho_global/n_eligible"] == 3066
    assert facts["c_num_bidir/delta_rho_within/sites"] == 167
    assert facts["c_num_bidir/delta_rho_global/sites"] == 184
    assert all(type(facts[k]) is int for k in facts if k.endswith(("/n_eligible", "/sites")))


def test_top_decile_and_zero_flip_facts() -> None:
    facts = {f["name"]: f["value"] for f in json.loads(_run().stdout)["archived_facts"]}
    assert facts["top_decile/neg_p05/site_equal"] == 0.5086957841205864
    assert facts["top_decile/neg_p05/n_matched"] == 2228
    assert facts["top_decile/neg_p05/sites"] == 119
    assert type(facts["top_decile/neg_p05/n_matched"]) is int
    assert facts["sensitivity/n_zero_flip_units"] == 0
    assert type(facts["sensitivity/n_zero_flip_units"]) is int
    assert [k for k, v in facts.items() if v is None] == ["sensitivity/rms_zero_flip"]


def test_denominator_flags_are_unique_per_factorial_row() -> None:
    facts = json.loads(_run().stdout)["archived_facts"]
    names = [f["name"] for f in facts if f["name"].startswith("denominator_pass/")]
    assert len(names) == 18 and len(set(names)) == 18
    assert all(len(n.split("/")) == 5 for n in names)
    assert not any(f["name"].startswith("diversity/") for f in facts)
    flags = {f["name"]: f["value"] for f in facts if f["name"] in names}
    assert all(type(v) is bool for v in flags.values())
    assert sum(flags.values()) == 4
    assert flags["denominator_pass/calibration/bidir/raw/recipient"] is True
    assert flags["denominator_pass/calibration/bidir/wt_subtracted/recipient"] is False


def test_self_check_is_labelled_synthetic() -> None:
    done = _run("--self-check")
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    names = [f["name"] for f in payload["self_check"]]
    assert names and all(n.startswith("synthetic_fp32_cpu_self_check/") for n in names)
    assert payload["recomputed"] == {}


def test_option_dependencies_are_rejected() -> None:
    six = [f"c{i}.npz" for i in range(6)]
    assert _run("--captures", *six).returncode != 0
    assert _run("--margins", "a", "b").returncode != 0
    assert _run("--variants", "v.csv", "--routes", "a", "b", "c").returncode != 0
    done = _run("--routes", "a", "b", "c")
    assert done.returncode != 0 and done.stdout == ""
    assert _run("--variants", "v.csv", "--margins", "a", "b", "--targets", "a", "b").returncode != 0
    done = _run("--variants", "v.csv", "--margins", "a", "b", "--targets", "a", "b", "c")
    assert done.returncode != 0 and done.stdout == ""
    assert "--targets requires --routes" in done.stderr
    done = _run("--targets", "a", "b", "c")
    assert done.returncode != 0 and done.stdout == ""


def test_variant_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    variants = tmp_path / "variants.csv"
    variants.write_text("variant_id,pos_real\nx,1\n", encoding="utf-8")
    done = _run("--variants", str(variants))
    assert done.returncode != 0
    assert done.stdout == ""
    assert "digest mismatch" in done.stderr


def _fixture(case: str) -> tuple[Inventory, InputTable]:
    """Synthetic score table with 3453 rows over sites 2..188, one defect per case, and a matching pin."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        (
            "variant_id",
            "pos_real",
            "s_m_fwd",
            "s_m_rev",
            "assay_AbundancePCA_value",
            "assay_MoCHI_ddG_f_value",
            "assay_RAF1_BindingPCA_value",
            "in_common_3_assays",
        )
    )
    for i in range(3453):
        if i < 2934:
            pos = 2 + i % 183
        elif i < 3066:
            pos = 2 if i == 2934 else 185
        else:
            pos = 186 + i % 3
        common = i < 2934
        if case == "swapped_flags" and i in (0, 2934):
            common = not common
        if case == "shifted_site" and pos == 100:
            pos = 189
        abundance = "" if i >= 3066 else repr(i / 1000)
        raf1 = repr(i / 500) if i < 2934 or 3066 <= i <= 3210 else ""
        ident = "v0" if case == "duplicate_id" and i == 1 else f"v{i}"
        rev = 191 - pos if case == "reverse_offset" and i == 5 else 190 - pos
        writer.writerow((ident, pos, pos + 1, rev, abundance, repr(-i / 1000), raf1, common))
    blob = out.getvalue().encode("utf-8")
    digest = hashlib.sha256(blob).hexdigest()
    public = read_inventory(_ROOT / "results")
    inv = Inventory(public.tables, public.reviews, {**public.inputs, "precision_scores": digest})
    return inv, InputTable("precision_scores", digest, blob)


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("duplicate_id", "variant_id must be nonblank and distinct"),
        ("shifted_site", "pos_real must cover exactly positions 2 through 188"),
        ("reverse_offset", "s_m_rev must equal 191"),
        ("swapped_flags", "differs from the finite three-assay intersection"),
    ],
)
def test_replay_rejects_wrong_support(case: str, error: str) -> None:
    inv, scores = _fixture(case)
    with pytest.raises(ValueError, match=error):
        verify_variants(inv, scores)


@pytest.mark.parametrize(
    "table",
    ["regressions", "selection", "drift", "precision_utility", "fidelity", "site_ranks", "selection_support"],
)
def test_replay_rejects_extra_rows(table: str) -> None:
    inv, scores = _fixture("clean")
    rows = inv.tables[table]
    extended = replace(inv, tables={**inv.tables, table: (*rows, rows[0])})
    with pytest.raises(ValueError, match="specification count"):
        verify_variants(extended, scores)


def test_replay_rejects_foreign_snapshot() -> None:
    _, scores = _fixture("clean")
    with pytest.raises(ValueError, match="input digest mismatch"):
        verify_variants(read_inventory(_ROOT / "results"), scores)


def test_tampered_results_are_rejected(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(_ROOT / "results", results)
    with (results / "manifest.json").open("ab") as handle:
        handle.write(b"\n")
    done = _run("--results", str(results))
    assert done.returncode != 0
    assert done.stdout == ""
