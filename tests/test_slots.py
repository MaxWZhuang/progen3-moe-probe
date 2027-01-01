from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import NoReturn

import numpy as np
import pytest
import torch

from progen3_moe.analysis import slots
from progen3_moe.analysis.slots import RouteFiles, SlotChecks, TargetFiles, verify_slots
from progen3_moe.reports import Inventory

_HEADER = "variant_id,pos_real,s_m_fwd,s_m_rev,in_cal_200,abs_dS_D16_vs_D32_ge_P90,wt_nll_harm\n"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inventory(variants: Path, runtime: Path, paired: Path, *, wrong: str = "") -> Inventory:
    pins = {
        "precision_scores": _digest(variants),
        "runtime_margins": _digest(runtime),
        "paired_margins": _digest(paired),
    }
    if wrong:
        pins[wrong] = "0" * 64
    return Inventory(tables={}, reviews={}, inputs=pins)


def _write_table(path: Path, rows: int = 3453, header: str = _HEADER) -> None:
    body = "".join(f"v{k},{k % 200},100,91,True,False,0.5\n" for k in range(rows))
    path.write_text(header + body, encoding="utf-8-sig")


def _files(tmp_path: Path, rows: int = 3453, header: str = _HEADER) -> tuple[Path, Path, Path]:
    variants, runtime, paired = (tmp_path / n for n in ("v.csv", "r.pt", "p.pt"))
    _write_table(variants, rows, header)
    small = torch.zeros(2, 2, 1, 192)
    torch.save({"lm": small, "w2": small, "pm": small}, runtime)
    torch.save({"ids": ["v0"]}, paired)
    return variants, runtime, paired


def _forbid_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("torch.load reached")

    monkeypatch.setattr(torch, "load", fail)


@pytest.mark.parametrize("wrong", ["precision_scores", "runtime_margins", "paired_margins"])
def test_wrong_input_digest_fails_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str
) -> None:
    variants, runtime, paired = _files(tmp_path)
    _forbid_load(monkeypatch)
    inv = _inventory(variants, runtime, paired, wrong=wrong)
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_slots(inv, variants, runtime, paired)


def test_wrong_route_digest_fails_before_inputs_and_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variants, runtime, paired = _files(tmp_path)
    routes = RouteFiles(*(tmp_path / n for n in ("w.pt", "b.bin", "t.bin")))
    for path in (routes.wild, routes.baseline, routes.runtime):
        path.write_bytes(b"not the pinned bytes")
    _forbid_load(monkeypatch)
    inv = _inventory(variants, runtime, paired, wrong="precision_scores")
    with pytest.raises(ValueError, match="route digest mismatch"):
        verify_slots(inv, variants, runtime, paired, routes)


@pytest.mark.parametrize("rows", [3452, 3454])
def test_row_count_is_exact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    variants, runtime, paired = _files(tmp_path, rows)
    inv = _inventory(variants, runtime, paired)
    _forbid_load(monkeypatch)
    with pytest.raises(ValueError, match="variant table layout"):
        verify_slots(inv, variants, runtime, paired)


def test_harm_column_must_be_unique(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    header = _HEADER.replace("\n", ",extra_nll_harm\n")
    variants, runtime, paired = _files(tmp_path, header=header)
    inv = _inventory(variants, runtime, paired)
    _forbid_load(monkeypatch)
    with pytest.raises(ValueError, match="variant table layout"):
        verify_slots(inv, variants, runtime, paired)


def test_two_harm_columns_in_rectangular_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    variants, runtime, paired = _files(tmp_path)
    lines = variants.read_text(encoding="utf-8-sig").splitlines()
    lines[0] += ",extra_nll_harm"
    lines[1:] = [line + ",0.25" for line in lines[1:]]
    variants.write_text("\n".join(lines) + "\n", encoding="utf-8-sig", newline="\n")
    inv = _inventory(variants, runtime, paired)
    _forbid_load(monkeypatch)
    with pytest.raises(ValueError, match="variant table layout"):
        verify_slots(inv, variants, runtime, paired)


def test_archives_open_weights_only_on_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    variants, runtime, paired = _files(tmp_path)
    inv = _inventory(variants, runtime, paired)
    calls: list[tuple[Path, dict[str, object]]] = []

    def record(path: Path, **kwargs: object) -> NoReturn:
        calls.append((path, kwargs))
        raise ValueError("stop")

    monkeypatch.setattr(torch, "load", record)
    with pytest.raises(ValueError, match="stop"):
        verify_slots(inv, variants, runtime, paired)
    assert calls == [(runtime, {"map_location": "cpu", "weights_only": True, "mmap": True})]


def test_mismatched_runtime_shape_is_rejected(tmp_path: Path) -> None:
    variants, runtime, paired = _files(tmp_path)
    inv = _inventory(variants, runtime, paired)
    with pytest.raises(ValueError, match="slots must be"):
        verify_slots(inv, variants, runtime, paired)


def test_public_records_are_frozen_and_slotted(tmp_path: Path) -> None:
    routes = RouteFiles(tmp_path, tmp_path, tmp_path)
    checks = SlotChecks(20, 20, 5, 2, 0.015625, 3447, 3453)
    for record in (routes, checks):
        assert not hasattr(record, "__dict__")
        with pytest.raises(dataclasses.FrozenInstanceError):
            record.__setattr__(dataclasses.fields(record)[0].name, 1)
    with pytest.raises(ValueError, match="nonnegative"):
        SlotChecks(-1, 0, 0, 0, 0.0, 0, 0)


def _target_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    names = ("baseline_targets", "precision_targets", "router_routes")
    baseline, precision, router = (tmp_path / f"{n}.bin" for n in names)
    for path in (baseline, precision, router):
        path.write_bytes(path.stem.encode("ascii"))
    return baseline, precision, router


def test_targets_without_routes_fail_before_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    variants, runtime, paired = _files(tmp_path)
    inv = _inventory(variants, runtime, paired)
    _forbid_load(monkeypatch)
    absent = TargetFiles(*(tmp_path / n for n in ("a.bin", "b.bin", "c.bin")))
    with pytest.raises(ValueError, match="routes"):
        verify_slots(inv, tmp_path / "x.csv", tmp_path / "y.pt", tmp_path / "z.pt", None, absent)


@pytest.mark.parametrize(
    "index", [0, 1, 2], ids=["baseline_targets", "precision_targets", "router_routes"]
)
def test_wrong_target_digest_fails_before_torch_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: int
) -> None:
    variants, runtime, paired = _files(tmp_path)
    paths = _target_paths(tmp_path)
    routes = tuple(tmp_path / f"{n}.bin" for n in ("route_wild", "route_baseline", "route_runtime"))
    for route in routes:
        route.write_bytes(route.stem.encode("ascii"))
    monkeypatch.setattr(slots, "_PINS", tuple(_digest(p) for p in routes))
    base = _inventory(variants, runtime, paired)
    inv = dataclasses.replace(base, inputs={**base.inputs, **{p.stem: _digest(p) for p in paths}})
    _forbid_load(monkeypatch)
    paths[index].write_bytes(b"altered bytes")
    with pytest.raises(ValueError, match=rf"^input digest mismatch: '{paths[index].stem}'$"):
        verify_slots(inv, variants, runtime, paired, RouteFiles(*routes), TargetFiles(*paths))


def test_target_files_are_frozen_and_slotted(tmp_path: Path) -> None:
    targets = TargetFiles(tmp_path, tmp_path, tmp_path)
    assert "TargetFiles" in slots.__all__
    assert [f.name for f in dataclasses.fields(targets)] == ["baseline", "precision", "router"]
    assert not hasattr(targets, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        targets.__setattr__("baseline", tmp_path)


def test_target_count_defaults_to_zero_and_rejects_negatives() -> None:
    assert SlotChecks(20, 20, 5, 2, 0.015625, 3447, 3453).targets == 0
    with pytest.raises(ValueError, match="nonnegative"):
        SlotChecks(20, 20, 5, 2, 0.015625, 3447, 3453, targets=-1)


_ARMS = ("A_32", "B_num", "C_num", "D_16", "E_fix")
_TERM_NAMES = (
    "excess_total",
    "excess_compute",
    "route_fwd",
    "route_pure",
    "interaction_nll",
    "t1_protection",
    "t2_residual_drift_and_weight_gap",
    "t3_fixed_route_bf16_noise",
)


def _term_values(v: tuple[float, ...]) -> tuple[float, ...]:
    a, b, c, d, e = v
    return (a - d, a - c, c - d, a - b, (c - d) - (a - b), d - e, e - c, c - a)


def test_target_terms_preserve_source_rounding() -> None:
    h = 2.0**-44
    raw = (-2.0 + h, -5.0, -8.0, -13.0, -13.0)
    wt = (-1.0, -2.0 + 2 * h, -3.0, -4.0, -5.0)
    cen = (-1.0, -3.0, -5.0, -9.0, -8.0 - 3 * h)
    inject = (-1.0, -3.0, -5.0, -9.0, -8.0)
    prefix = (-1.0, -2.0, -3.0, -4.0, -5.0)
    sources = {
        "full_raw": raw,
        "full_WT": wt,
        "full_centered": cen,
        "post_raw": inject,
        "post_WT": (0.0,) * 5,
        "post_centered": inject,
        "prefix_raw": prefix,
    }
    columns = {key: _term_values(vec) for key, vec in sources.items()}
    expected: tuple[dict[str, str], ...] = tuple(
        {"term": name, **{key: repr(vals[k]) for key, vals in columns.items()}}
        for k, name in enumerate(_TERM_NAMES)
    )
    variant = {f"LL_{a}_bidir": repr(x) for a, x in zip(_ARMS, raw, strict=True)}
    variant |= {f"wt_LL_{a}_bidir": repr(x) for a, x in zip(_ARMS, wt, strict=True)}
    variant |= {f"S_{a}_bidir": repr(x) for a, x in zip(_ARMS, cen, strict=True)}
    sm = np.array([[3, 188], [189, 2]], dtype=np.int64)
    wild = np.zeros((5, 2, 191), dtype=np.float64)
    wild[:, :, 0] = np.array(prefix)[:, None]
    ll = np.repeat(wild[:, None], 2, axis=1)
    for row in range(2):
        for side in range(2):
            ll[:, row, side, sm[row, side] - 1] = np.array(inject)
    tab = slots._Table(
        ("first", "second"),
        np.array([2, 188], dtype=np.int64),
        sm,
        np.array([True, False]),
        np.array([False, True]),
        np.array([True, True]),
    )
    rows = (variant, dict(variant))
    assert slots._terms(Inventory({"target_terms": expected}, {}, {}), tab, rows, ll, wild) == 8
    altered = ({**expected[0], "full_raw": repr(11.0)}, *expected[1:])
    with pytest.raises(ValueError, match="full_raw"):
        slots._terms(Inventory({"target_terms": altered}, {}, {}), tab, rows, ll, wild)
