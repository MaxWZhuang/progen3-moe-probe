from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_figures.py"
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), os.environ.get("PYTHONPATH", ""))),
    "CUDA_VISIBLE_DEVICES": "-1",
}
SVG_NS = "{http://www.w3.org/2000/svg}"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
        env=ENV,
    )


def _source(name: str, **match: str) -> dict[str, str]:
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as handle:
        hits = [r for r in csv.DictReader(handle) if all(r[k] == v for k, v in match.items())]
    assert len(hits) == 1
    return hits[0]


def _expected() -> list[tuple[str, str, str, str]]:
    u = {"n_boot": "1000"}
    sources = [
        ("A", "utility", {"group": "abundance", "measure": "u", **u}, "estimate"),
        ("A", "utility", {"group": "abundance", "measure": "u_pair_pooled", **u}, "estimate"),
        ("A", "utility", {"group": "high_snr", "measure": "equal_site_defined", **u}, "estimate"),
        ("A", "utility", {"group": "high_snr", "measure": "pair_weighted", **u}, "estimate"),
        ("B", "drift", {"arm": "C_num", "direction": "bidir", "quantity": "raw"}, "estimate"),
        ("B", "drift", {"arm": "C_num", "direction": "bidir", "quantity": "loo_R4"}, "estimate"),
        ("B", "drift", {"arm": "C_num", "direction": "bidir", "quantity": "loo_total"}, "estimate"),
        ("C", "overlap", {"adjustment": "raw"}, "odds_ratio"),
        ("C", "overlap", {"adjustment": "wt100"}, "odds_ratio"),
        ("C", "overlap", {"adjustment": "mut100"}, "odds_ratio"),
        ("C", "overlap", {"adjustment": "mut500"}, "odds_ratio"),
        ("C", "splines", {"adjustment": "joint", "knots": "reduced", "converged": "True"}, "odds_ratio"),
    ]
    out = []
    for panel, name, match, column in sources:
        row = _source(name, **match)
        out.append((panel, row[column], row["low"], row["high"]))
    return out


def _copy_results(tmp_path: Path) -> Path:
    dest = tmp_path / "results_copy"
    shutil.copytree(ROOT / "results", dest)
    return dest


def test_rows_match_source_decimal_strings(tmp_path: Path) -> None:
    out = tmp_path / "out"
    proc = _run("--out", str(out))
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["rows"] == 12
    assert report["files"] == ["estimates.csv", "evidence.svg"]
    assert report["hardware_verification"] == "pending_hardware_verification"
    assert report["scientific_review"] == "scoped_retrospective_and_diagnostic_review"
    assert report["scope"]
    assert str(tmp_path) not in proc.stdout
    with (out / "estimates.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == ["panel", "label", "estimate", "low", "high", "table", "selector"]
    got = [(r["panel"], r["estimate"], r["low"], r["high"]) for r in rows]
    assert got == _expected()
    assert len(got) == 12


def test_svg_is_well_formed_flat_and_null_scale(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run("--out", str(out)).returncode == 0
    raw = (out / "evidence.svg").read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    text = raw.decode("utf-8")
    for banned in ("<image", "<script", "<style", "@import", "url(", "href"):
        assert banned not in text
    root = ET.fromstring(text)
    assert root.get("role") == "img"
    assert root.find(f"{SVG_NS}title") is not None
    assert root.find(f"{SVG_NS}desc") is not None
    assert len(root.findall(f"{SVG_NS}circle")) == 12
    dashed = [e for e in root.iter(f"{SVG_NS}line") if e.get("stroke-dasharray")]
    nulls = sorted(float(e.get("x1", "nan")) for e in dashed)
    left, right = 380.0, 860.0
    expected = [
        left + 0.5 * (right - left),
        left + (0.002 / 0.012) * (right - left),
        left + math.log(1 / 0.8) / math.log(22 / 0.8) * (right - left),
    ]
    assert len(nulls) == 3
    for got, want in zip(nulls, sorted(expected), strict=True):
        assert abs(got - want) < 0.006


def test_output_is_deterministic(tmp_path: Path) -> None:
    for name in ("one", "two"):
        assert _run("--out", str(tmp_path / name)).returncode == 0
    for name in ("evidence.svg", "estimates.csv"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    assert (tmp_path / "one" / "evidence.svg").read_bytes() == (ROOT / "results" / "evidence.svg").read_bytes()


def test_existing_outputs_are_not_overwritten(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run("--out", str(out)).returncode == 0
    before = {n: (out / n).read_bytes() for n in ("evidence.svg", "estimates.csv")}
    proc = _run("--out", str(out))
    assert proc.returncode != 0
    assert proc.stdout == ""
    assert before == {n: (out / n).read_bytes() for n in before}


def test_output_inside_results_is_rejected(tmp_path: Path) -> None:
    res = _copy_results(tmp_path)
    before = sorted(p.name for p in res.iterdir())
    for out in (res, res / "sub", res / "sub" / "deeper"):
        proc = _run("--results", str(res), "--out", str(out))
        assert proc.returncode != 0
        assert proc.stdout == ""
    assert sorted(p.name for p in res.iterdir()) == before


def test_tampered_inputs_fail_before_writing(tmp_path: Path) -> None:
    for name in ("utility.csv", "overlap.csv"):
        res = _copy_results(tmp_path / name.split(".")[0])
        with (res / name).open("a", encoding="utf-8", newline="") as handle:
            handle.write("\n")
        out = tmp_path / f"out_{name}"
        proc = _run("--results", str(res), "--out", str(out))
        assert proc.returncode != 0
        assert proc.stdout == ""
        assert not out.exists()


def test_out_is_required() -> None:
    proc = _run()
    assert proc.returncode != 0
    assert proc.stdout == ""


def test_plot_coordinates_and_label_roundtrip(tmp_path: Path) -> None:
    out = tmp_path / "out"
    proc = _run("--out", str(out))
    assert proc.returncode == 0, proc.stderr
    with (out / "estimates.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert all(len(r) == 7 and None not in r.values() for r in rows)
    commas = {r["label"] for r in rows if "," in r["label"]}
    assert commas == {"Pooled pairs · 25,406 pairs", "High SNR · 9,200 pairs"}
    root = ET.fromstring((out / "evidence.svg").read_text(encoding="utf-8"))
    texts = {e.text for e in root.iter(f"{SVG_NS}text")}
    assert all(r["label"] in texts for r in rows)

    scales = {"A": (-0.016, 0.016, False), "B": (-0.002, 0.010, False), "C": (0.8, 22.0, True)}
    left, right = 380, 860

    def column(panel: str, text: str) -> str:
        lo, hi, log = scales[panel]
        a, b, c = (math.log(t) if log else t for t in (lo, float(text), hi))
        return f"{left + (b - a) / (c - a) * (right - left):.2f}"

    expected = _expected()
    circles = [e.get("cx") for e in root.iter(f"{SVG_NS}circle")]
    spans = [(e.get("x1"), e.get("x2")) for e in root.iter(f"{SVG_NS}line") if e.get("stroke-width") == "2.4"]
    assert circles == [column(p, est) for p, est, _, _ in expected]
    assert spans == [(column(p, lo), column(p, hi)) for p, _, lo, hi in expected]
