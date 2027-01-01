from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from progen3_moe import artifacts
from progen3_moe.analysis import captures
from progen3_moe.analysis.captures import CaptureFiles, Confirmation, verify_captures
from progen3_moe.reports import Inventory

_KEYS = (
    "references",
    "calibration_panel",
    "reference_arrays",
    "calibration_arrays",
    "prefix_arrays",
    "dense_arrays",
    "precision_scores",
)


def _build(root: Path) -> tuple[Inventory, CaptureFiles, Path]:
    paths = {key: root / f"{key}.bin" for key in _KEYS}
    for key, path in paths.items():
        path.write_bytes(key.encode("ascii"))
    inv = Inventory(tables={}, reviews={}, inputs={key: artifacts.sha256(path) for key, path in paths.items()})
    files = CaptureFiles(
        references=paths["references"],
        calibration_panel=paths["calibration_panel"],
        reference_arrays=paths["reference_arrays"],
        calibration_arrays=paths["calibration_arrays"],
        prefix_arrays=paths["prefix_arrays"],
        dense_arrays=paths["dense_arrays"],
    )
    return inv, files, paths["precision_scores"]


@pytest.mark.parametrize("key", _KEYS)
def test_digest_mismatch_precedes_parsing(tmp_path: Path, key: str) -> None:
    inv, files, variants = _build(tmp_path)
    target = variants if key == "precision_scores" else getattr(files, key)
    target.write_bytes(b"not a document")
    with pytest.raises(ValueError, match="input digest mismatch"):
        verify_captures(inv, files, variants)


def test_matching_digests_reach_the_parser(tmp_path: Path) -> None:
    inv, files, variants = _build(tmp_path)
    with pytest.raises(ValueError):
        verify_captures(inv, files, variants)


def test_inputs_are_left_unmodified(tmp_path: Path) -> None:
    inv, files, variants = _build(tmp_path)
    before = {p: p.read_bytes() for p in (*dataclasses.astuple(files), variants)}
    with pytest.raises(ValueError):
        verify_captures(inv, files, variants)
    assert before == {p: p.read_bytes() for p in before}
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(f"{k}.bin" for k in _KEYS)


def test_confirmation_is_frozen_and_validated() -> None:
    ok = Confirmation(6, 8, 8, 0.0, 0.2, 0.1)
    assert dataclasses.replace(ok, factorials=7).factorials == 7
    with pytest.raises(ValueError, match="group counts"):
        Confirmation(0, 8, 8, 0.0, 0.2, 0.1)
    with pytest.raises(ValueError, match="maxima"):
        Confirmation(6, 8, 8, float("nan"), 0.2, 0.1)
    with pytest.raises(ValueError, match="maxima"):
        Confirmation(6, 8, 8, 0.0, -0.2, 0.1)


def test_confirmation_added_counts_default_to_zero_and_reject_negatives() -> None:
    ok = Confirmation(18, 8, 8, 0.0, 0.2, 0.1)
    assert (ok.factorials, ok.dense_groups, ok.prefix_groups) == (18, 8, 8)
    assert (ok.weight_shifts, ok.dense_estimates, ok.dense_support) == (0, 0, 0)
    assert [f.name for f in dataclasses.fields(ok)][-3:] == ["weight_shifts", "dense_estimates", "dense_support"]
    with pytest.raises(ValueError, match="nonnegative"):
        Confirmation(18, 8, 8, 0.0, 0.2, 0.1, weight_shifts=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        Confirmation(18, 8, 8, 0.0, 0.2, 0.1, dense_estimates=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        Confirmation(18, 8, 8, 0.0, 0.2, 0.1, dense_support=-1)


def test_weight_policy_table_values() -> None:
    ll = np.tile(np.array([-2.0, -3.0, -5.0, -10.0, -6.0, -7.0, -8.0, -4.0]), (4, 1))
    site = np.array([3, 7, 11, 19], dtype=np.int64)
    common = {
        "panel": "calibration",
        "direction": "bidir",
        "units": "raw",
        "sign": "NLL",
        "n": "4",
        "total": "8.0",
        "total_low": "8.0",
        "total_high": "8.0",
        "denominator_pass": "True",
    }
    recipient = {**common, "weights": "recipient", "compute": "3.0", "route_forward": "5.0"}
    recipient |= {"route_pure": "1.0", "interaction": "4.0", "raw_ratio": "0.625", "guarded_ratio": "0.625"}
    donor = {**common, "weights": "donor", "compute": "6.0", "route_forward": "2.0"}
    donor |= {"route_pure": "2.0", "interaction": "0.0", "raw_ratio": "0.25", "guarded_ratio": "0.25"}
    inv = Inventory({"factorial": (recipient, donor)}, {}, {})
    for weights in ("recipient", "donor"):
        assert captures._factorial(inv, "calibration", "bidir", "raw", weights, ll, site) == 0.0
    altered = Inventory({"factorial": (recipient, {**donor, "interaction": "1.0"})}, {}, {})
    with pytest.raises(ValueError, match="interaction"):
        captures._factorial(altered, "calibration", "bidir", "raw", "donor", ll, site)
