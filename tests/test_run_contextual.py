from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import pytest

_ROOT = Path(__file__).resolve().parents[1]


class _Report(TypedDict):
    hardware_verification: str
    scientific_review: str
    sites: dict[str, int]
    estimates: dict[str, float]
    bootstrap: dict[str, float]
    pooled_transitions: dict[str, int]
    permutations: dict[str, float]
    windows: dict[str, int]
    evidence_scopes: dict[str, str]


class _SelfCheckReport(TypedDict):
    self_check: dict[str, float]
    evidence_scopes: dict[str, str]


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(_ROOT / "src"), os.environ.get("PYTHONPATH", ""))),
        "CUDA_VISIBLE_DEVICES": "-1",
    }
    return subprocess.run(
        [sys.executable, "-B", str(_ROOT / "scripts" / "run_contextual_routing.py"), *args],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )


@pytest.fixture(scope="module")
def report() -> _Report:
    done = _run()
    assert done.returncode == 0, done.stderr
    assert "NaN" not in done.stdout and "Infinity" not in done.stdout
    assert str(_ROOT) not in done.stdout
    assert len(done.stdout.strip().splitlines()) == 1
    parsed: _Report = json.loads(done.stdout)
    return parsed


def test_counts_and_scopes(report: _Report) -> None:
    assert report["hardware_verification"] == "pending_hardware_verification"
    assert report["scientific_review"] == "scoped_retrospective_and_diagnostic_review"
    assert report["sites"] == {"total": 167, "defined_snr": 166, "qualifying": 147, "snr_pairs": 9200}
    assert report["evidence_scopes"]["bootstrap_large"] == "equal_site_u_only"
    assert report["evidence_scopes"]["self_check"] == "not_requested"


def test_utility_and_bootstrap_values(report: _Report) -> None:
    assert report["estimates"]["u"] == -0.0008173423650518993
    assert report["estimates"]["u_pair_pooled"] == -0.001062741084783122
    assert report["estimates"]["equal_site_defined"] == -0.0027684671313651446
    assert report["estimates"]["pair_weighted"] == -0.0002173913043478261
    assert report["estimates"]["filtered_ge_min_pairs"] == -0.0001973468588507374
    assert report["bootstrap"]["u_se_1000"] == 0.002036195109883723
    assert report["bootstrap"]["u_se_5000"] == 0.001985636231332439
    assert report["bootstrap"]["u_ci_low_5000"] == -0.004685901619159714
    assert report["bootstrap"]["u_ci_high_5000"] == 0.002964414742062998
    assert report["bootstrap"]["u_valid_5000"] == 5000


def test_pooled_transitions_and_permutations(report: _Report) -> None:
    t = report["pooled_transitions"]
    assert (t["replay0_native0"], t["replay0_native2"], t["replay2_native0"], t["replay2_native2"]) == (
        8989,
        548,
        575,
        15294,
    )
    assert sum(t.values()) == 25406
    p = report["permutations"]
    assert p["S_D_fwd_W"] == 0.42857142857142855
    assert p["delta_ctx_rev_W_p"] == 0.004079254079254079
    assert len(p) == 18


def test_window_endpoints(report: _Report) -> None:
    assert report["windows"] == {
        "forward_first": 46,
        "forward_last": 56,
        "reverse_first": 19,
        "reverse_last": 1,
        "blind_forward_first": 26,
        "blind_forward_last": 44,
        "blind_reverse_first": 44,
        "blind_reverse_last": 26,
        "outer_first": 1,
        "outer_last": 56,
    }


def test_self_check() -> None:
    done = _run("--self-check")
    assert done.returncode == 0, done.stderr
    out: _SelfCheckReport = json.loads(done.stdout)
    assert out["self_check"]["self_identity_max_abs"] == 0.0
    assert out["self_check"]["toy_closure"] < 1e-12
    assert out["evidence_scopes"]["self_check"] == "synthetic_cpu_fp32_17_layer"


def test_tampered_fixture_rejected(tmp_path: Path) -> None:
    copy = tmp_path / "fixtures"
    shutil.copytree(_ROOT / "tests" / "fixtures", copy)
    with (copy / "sites.json").open("a", encoding="utf-8") as handle:
        handle.write(" ")
    done = _run("--fixtures", str(copy))
    assert done.returncode != 0
    assert done.stdout == ""
    assert "ValueError" in done.stderr


def test_bad_hash_optional_input_rejected(tmp_path: Path) -> None:
    for flag in ("--variants", "--donors"):
        path = tmp_path / f"{flag[2:]}.csv"
        path.write_text("pos_real\n1\n", encoding="utf-8")
        done = _run(flag, str(path))
        assert done.returncode != 0
        assert done.stdout == ""
        assert "digest mismatch" in done.stderr
