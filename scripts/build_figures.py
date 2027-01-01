"""Forest-plot figure and estimate table from the pinned result inventory."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from progen3_moe.reports import Inventory, read_inventory

_W, _H = 1180, 902
_LABEL_X, _PX0, _PX1, _TEXT_X = 56, 380, 860, 1136
_STEP = 32
_NAMES = ("evidence.svg", "estimates.csv")
_INK, _MUTED = "#2b2b2b", "#666666"
_TITLE = "Expert routing and numerical precision in ProGen3-339M"
_CAPTION = (
    "Intervals use 1,000 site resamples. The open circle uses a site-clustered interval for the spline.",
    "A includes 2,967 variants at sites with at least 10 observations. B holds FP32 expert choices fixed.",
    "B compares BF16 with FP32. The corrected rows subtract the mean shift of other variants at the site.",
    "C bins FP32 logit margins within layers and adjusts for layer and domain in the binned rows.",
    "The full spline showed quasi-separation. Mutant margins may mediate the association. C is descriptive.",
)
_SCOPE = (
    (
        "Panel A shows native minus wild-type replay concordance within site for 2,967 variants at "
        "positions with K>=10 observations, with site-bootstrap 95% intervals from 1000 draws."
    ),
    (
        "Panel B shows the change in global Spearman rho for C_num versus A_32 bidirectional over "
        "3,066 variants, with bootstrap 95% intervals. The positional corrections subtract the mean "
        "shift of the other variants at the same site before reranking."
    ),
    (
        "Panel C shows odds ratios on a log scale for 739 variants with bootstrap 95% intervals "
        "except the site-clustered reduced joint spline. The full-knot fit is not shown."
    ),
    (
        "All results are local CPU replays of pinned tables with no model forwards. "
        "Associations are not causal estimates."
    ),
)


@dataclass(frozen=True, slots=True)
class _Panel:
    title: str
    color: str
    lo: float
    hi: float
    ticks: tuple[str, ...]
    null: float
    log: bool
    fmt: str
    top: int

    def __post_init__(self) -> None:
        if not self.lo < self.null < self.hi or (self.log and self.lo <= 0.0):
            raise ValueError("invalid axis")

    def x(self, v: float) -> float:
        """Abscissa of ``v`` on the axis, linear or logarithmic."""
        a, b, c = (math.log(t) if self.log else t for t in (self.lo, v, self.hi))
        return _PX0 + (b - a) / (c - a) * (_PX1 - _PX0)


@dataclass(frozen=True, slots=True)
class _Spec:
    panel: str
    label: str
    table: str
    column: str
    selector: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _Row:
    panel: str
    label: str
    estimate: str
    low: str
    high: str
    table: str
    selector: str

    def __post_init__(self) -> None:
        e, lo, hi = (float(s) for s in (self.estimate, self.low, self.high))
        if not all(math.isfinite(v) for v in (e, lo, hi)) or not lo <= e <= hi:
            raise ValueError("nonfinite, inverted or misplaced interval")
        if any(c in self.label for c in '"\n') or any(c in self.selector for c in ',"\n'):
            raise ValueError("delimiter in text field")

    def values(self) -> tuple[float, float, float]:
        return float(self.estimate), float(self.low), float(self.high)


_PANELS = (
    _Panel(
        "A · AbundancePCA within-site concordance, native minus wild-type replay",
        "#176d70",
        -0.016,
        0.016,
        ("-0.016", "-0.008", "0", "0.008", "0.016"),
        null=0.0,
        log=False,
        fmt="+.4f",
        top=140,
    ),
    _Panel(
        "B · AbundancePCA change in global Spearman ρ, C_num minus A_32 · 3,066 variants",
        "#a5490c",
        -0.002,
        0.010,
        ("-0.002", "0", "0.002", "0.004", "0.006", "0.008", "0.010"),
        null=0.0,
        log=False,
        fmt="+.4f",
        top=362,
    ),
    _Panel(
        "C · Overlap of context and precision routing changes, odds ratio, log scale · 739 variants",
        "#1f3a5f",
        0.8,
        22.0,
        ("1", "2", "4", "8", "16"),
        null=1.0,
        log=True,
        fmt=".3f",
        top=552,
    ),
)
_DOT = "·"
_SPECS = (
    _Spec("A", f"Equal sites {_DOT} 167 sites", "utility", "estimate",
          (("group", "abundance"), ("measure", "u"), ("n_boot", "1000"))),
    _Spec("A", f"Pooled pairs {_DOT} 25,406 pairs", "utility", "estimate",
          (("group", "abundance"), ("measure", "u_pair_pooled"), ("n_boot", "1000"))),
    _Spec("A", f"High SNR {_DOT} 166 sites", "utility", "estimate",
          (("group", "high_snr"), ("measure", "equal_site_defined"), ("n_boot", "1000"))),
    _Spec("A", f"High SNR {_DOT} 9,200 pairs", "utility", "estimate",
          (("group", "high_snr"), ("measure", "pair_weighted"), ("n_boot", "1000"))),
    _Spec("B", "Uncorrected", "drift", "estimate", (("arm", "C_num"), ("direction", "bidir"), ("quantity", "raw"))),
    _Spec("B", "Subtract mean suffix shift", "drift", "estimate",
          (("arm", "C_num"), ("direction", "bidir"), ("quantity", "loo_R4"))),
    _Spec("B", "Subtract mean total shift", "drift", "estimate",
          (("arm", "C_num"), ("direction", "bidir"), ("quantity", "loo_total"))),
    _Spec("C", "Unadjusted", "overlap", "odds_ratio", (("adjustment", "raw"),)),
    _Spec("C", f"WT margin {_DOT} 100 bins", "overlap", "odds_ratio", (("adjustment", "wt100"),)),
    _Spec("C", f"Mutant margin {_DOT} 100 bins", "overlap", "odds_ratio", (("adjustment", "mut100"),)),
    _Spec("C", f"Mutant margin {_DOT} 500 bins", "overlap", "odds_ratio", (("adjustment", "mut500"),)),
    _Spec("C", f"Joint spline {_DOT} reduced", "splines", "odds_ratio",
          (("adjustment", "joint"), ("knots", "reduced"), ("converged", "True"))),
)


def _collect(inv: Inventory) -> tuple[_Row, ...]:
    rows: list[_Row] = []
    for spec in _SPECS:
        src = inv.one(spec.table, **dict(spec.selector))
        row = _Row(spec.panel, spec.label, src[spec.column], src["low"], src["high"], spec.table,
                   ";".join(f"{k}={v}" for k, v in spec.selector))
        panel = _PANELS[ord(spec.panel) - 65]
        _, lo, hi = row.values()
        if lo < panel.lo or hi > panel.hi:
            raise ValueError("interval clipped by axis")
        rows.append(row)
    if len(rows) != 12:
        raise ValueError("expected twelve rows")
    return tuple(rows)


def _t(x: int, y: int, s: str, size: int, fill: str, anchor: str = "start", weight: str = "400") -> str:
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(s)}</text>')


def _svg(rows: tuple[_Row, ...]) -> str:
    out = [
        (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_W}" height="{_H}" viewBox="0 0 {_W} {_H}" '
         'role="img" aria-labelledby="t d" font-family="Arial,sans-serif">'),
        f'<title id="t">{_TITLE}</title>',
        ('<desc id="d">Three panels show within-site concordance, rank correlation shifts '
         'and routing overlap with 95% intervals.</desc>'),
        f'<rect width="{_W}" height="{_H}" fill="#fcfcfa"/>',
        _t(44, 64, _TITLE, 28, _INK, weight="600"),
        _t(44, 92, "KRAS4B   /   Estimates and 95% intervals", 16, _MUTED),
    ]
    for p, panel in enumerate(_PANELS):
        rule, first = panel.top - 32, panel.top + 38
        axis = first + _STEP * sum(r.panel == "ABC"[p] for r in rows) - _STEP + 20
        nx = f"{panel.x(panel.null):.2f}"
        out += [
            f'<line x1="44" y1="{rule}" x2="{_W - 44}" y2="{rule}" stroke="#d6d6d0"/>',
            _t(44, panel.top, panel.title, 17, panel.color, weight="600"),
            _t(_TEXT_X, panel.top, "estimate [95% interval]", 13, _MUTED, "end"),
            f'<line x1="{nx}" y1="{first - 16}" x2="{nx}" y2="{axis}" stroke="#808080" stroke-dasharray="4 4"/>',
        ]
        ticks = "".join(f"M{panel.x(float(t)):.2f} {axis}v5" for t in panel.ticks)
        out.append(f'<path d="M{_PX0} {axis}H{_PX1}{ticks}" fill="none" stroke="#444444"/>')
        out += [_t(round(panel.x(float(t))), axis + 22, t, 13, "#444444", "middle") for t in panel.ticks]
        for i, row in enumerate(r for r in rows if r.panel == "ABC"[p]):
            y, (e, lo, hi) = first + _STEP * i, row.values()
            xe, xl, xh = (f"{panel.x(v):.2f}" for v in (e, lo, hi))
            fill = "#ffffff" if row.table == "splines" else panel.color
            text = f"{e:{panel.fmt}} [{lo:{panel.fmt}}, {hi:{panel.fmt}}]"
            out += [
                _t(_LABEL_X, y + 5, row.label, 15, _INK),
                f'<line x1="{xl}" y1="{y}" x2="{xh}" y2="{y}" stroke="{panel.color}" stroke-width="2.4"/>',
                f'<circle cx="{xe}" cy="{y}" r="5.5" fill="{fill}" stroke="{panel.color}" stroke-width="2"/>',
                _t(_TEXT_X, y + 5, text, 15, _INK, "end"),
            ]
    out += [_t(44, 800 + 18 * i, line, 14, "#555555") for i, line in enumerate(_CAPTION)]
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _csv(rows: tuple[_Row, ...]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("panel", "label", "estimate", "low", "high", "table", "selector"))
    writer.writerows((r.panel, r.label, r.estimate, r.low, r.high, r.table, r.selector) for r in rows)
    return buffer.getvalue()


def _target(results: Path, out: Path) -> Path:
    base, target = results.resolve(), out.resolve()
    if out.is_symlink() or target == base or base in target.parents:
        raise ValueError("output location is a symlink or lies within the results directory")
    if target.exists() and not target.is_dir():
        raise ValueError("output location is not a directory")
    if any((target / name).exists() or (target / name).is_symlink() for name in _NAMES):
        raise ValueError("refusing to overwrite existing output")
    return target


def _write(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the evidence figure and its estimate table.")
    parser.add_argument(
        "--results", type=Path, default=Path("results"), help="directory of pinned aggregate results"
    )
    parser.add_argument("--out", type=Path, required=True, help="fresh directory for evidence.svg and estimates.csv")
    args = parser.parse_args(argv)
    results: Path = args.results
    out: Path = args.out
    target = _target(results, out)
    inv = read_inventory(results)
    rows = _collect(inv)
    target.mkdir(parents=True, exist_ok=True)
    _write(target / _NAMES[0], _svg(rows))
    _write(target / _NAMES[1], _csv(rows))
    report = {
        "files": sorted(_NAMES),
        "hardware_verification": inv.hardware_verification,
        "rows": len(rows),
        "scientific_review": inv.scientific_review,
        "scope": list(_SCOPE),
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
