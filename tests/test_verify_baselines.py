from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
_ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join((str(root / "src"), os.environ.get("PYTHONPATH", ""))),
    "CUDA_VISIBLE_DEVICES": "-1",
}


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(root / "scripts" / "verify_baselines.py"), *args],
        cwd=root,
        env=_ENV,
        capture_output=True,
        check=False,
        text=True,
    )


def _fails(proc: subprocess.CompletedProcess[str]) -> None:
    assert proc.returncode != 0
    assert proc.stdout == ""


def test_default_run_reports_archived_evidence_only() -> None:
    proc = _run()
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["hardware_verification"] == "pending_hardware_verification"
    assert report["scientific_review"] == "scoped_retrospective_and_diagnostic_review"
    assert set(report["evidence_scopes"]) == {
        "file_verification",
        "archived_values",
        "recomputation",
        "determinism",
    }
    assert not any(v.startswith("recomputed:") for v in report["verified"])
    assert "archived:fixed_rms" in report["verified"]
    assert report["scorer"]["sum_max_abs"] < 1e-5
    assert report["scorer"]["mean_max_abs"] < 1e-5
    assert set(report["drifts"]) == {"default_vs_math", "reduction", "synthetic_reduction"}
    assert report["cohorts"]["fixed_bucket_m/n_sequences"] == 256
    assert report["cohorts"]["dynamic_bucket/n_post_mutation_decisions"] == 415616
    assert all(report["prefix"][k] == 0.0 for k in report["prefix"] if "_fixed/" in k)
    assert str(root) not in proc.stdout


def test_invalid_flag_is_rejected() -> None:
    proc = _run("--no-such-flag")
    assert proc.returncode == 2
    assert proc.stdout == ""


def test_panel_requires_controls() -> None:
    proc = _run("--panel", "panel.csv")
    _fails(proc)
    assert "together" in proc.stderr


def test_wrong_pin_digest_is_rejected(tmp_path: Path) -> None:
    pins = tmp_path / "pins.json"
    pins.write_text((root / "configs" / "progen3_339m_pins.json").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    proc = _run("--pins", str(pins))
    _fails(proc)
    assert "digest mismatch" in proc.stderr


def test_tampered_results_are_rejected(tmp_path: Path) -> None:
    results = tmp_path / "results"
    shutil.copytree(root / "results", results)
    table = results / "numerics.csv"
    table.write_text(table.read_text(encoding="utf-8").replace("scorer,sum_max_abs,0.0", "scorer,sum_max_abs,0.5"), encoding="utf-8")
    _fails(_run("--results", str(results)))


def test_tampered_score_files_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "scores.csv"
    bad.write_text("pos_real,abundance\n1,0.5\n", encoding="utf-8")
    for flag in ("--kras", "--gb1", "--fold"):
        proc = _run(flag, str(bad))
        _fails(proc)
        assert "digest mismatch" in proc.stderr
    panel = tmp_path / "panel.csv"
    panel.write_text("x\n", encoding="utf-8")
    _fails(_run("--panel", str(panel), "--controls", str(panel)))


def test_weights_directory_without_members_is_rejected(tmp_path: Path) -> None:
    _fails(_run("--weights", str(tmp_path)))
