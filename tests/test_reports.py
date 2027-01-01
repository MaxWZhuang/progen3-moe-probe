"""Digest chain, shape and selector contracts for the aggregate tables."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import cast, get_type_hints

import pytest

from progen3_moe import reports
from progen3_moe.reports import Inventory, read_inventory

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _copy(tmp_path: Path) -> Path:
    target = tmp_path / "results"
    shutil.copytree(RESULTS, target)
    return target


def _repin(monkeypatch: pytest.MonkeyPatch, root: Path, manifest: object) -> None:
    data = json.dumps(manifest, indent=2).encode("utf-8")
    (root / "manifest.json").write_bytes(data)
    monkeypatch.setattr(reports, "_MANIFEST_SHA256", hashlib.sha256(data).hexdigest())


def _manifest(root: Path) -> dict[str, object]:
    loaded: object = json.loads((root / "manifest.json").read_bytes())
    assert isinstance(loaded, dict)
    return {str(k): v for k, v in loaded.items()}


def test_real_results_load() -> None:
    inventory = read_inventory(RESULTS)
    assert len(inventory.tables) == 46
    assert sum(len(rows) for rows in inventory.tables.values()) == 1252
    provenance: object = json.loads((RESULTS / "provenance.json").read_bytes())
    assert isinstance(provenance, dict)
    assert len(provenance["inputs"]) == 19
    assert inventory.inputs == provenance["inputs"]
    states = list(inventory.reviews.values())
    assert "pending_scientific_review" not in states
    assert states[-3:] == ["scoped_retrospective_pass", "scoped_diagnostic_pass", "scoped_recovery_pass"]
    assert states[:3] == ["historical_review_pass"] * 3
    assert inventory.hardware_verification == "pending_hardware_verification"
    assert inventory.scientific_review == "scoped_retrospective_and_diagnostic_review"


def test_rows_are_immutable() -> None:
    inventory = read_inventory(RESULTS)
    row = inventory.tables["context_shortlists"][0]
    key = next(iter(row))
    with pytest.raises(TypeError):
        cast(MutableMapping[str, object], row)[key] = "changed"
    with pytest.raises(TypeError):
        cast(MutableMapping[str, object], inventory.tables)["extra"] = ()


def test_source_reports_match_ordered_fixture_vector() -> None:
    provenance: object = json.loads((RESULTS / "provenance.json").read_bytes())
    index: object = json.loads((ROOT / "tests" / "fixtures" / "index.json").read_bytes())
    assert isinstance(provenance, dict)
    assert isinstance(index, dict)
    sources = provenance["sources"]
    assert isinstance(sources, dict)
    digests = [entry["report_sha256"] for entry in sources.values()]
    assert digests == index["source_reports"]


def test_changed_manifest_rejected(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    with (root / "manifest.json").open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        read_inventory(root)


def test_changed_table_rejected(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    with (root / "zones.csv").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        read_inventory(root)


def test_changed_provenance_rejected(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    with (root / "provenance.json").open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        read_inventory(root)


def test_unsupported_schema_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    manifest["schema"] = 2
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="schema"):
        read_inventory(root)


def test_historical_panel_scope() -> None:
    pinned = "a3dddec8adb78ec87d1059e60241e758561c1d4a95956153d15d19a1427e2a30"
    raw = (RESULTS / "hardware_verification.json").read_bytes()
    manifest = _manifest(RESULTS)
    assert manifest["hardware_verification"] == "pending_hardware_verification"
    assert manifest["historical_panel_sha256"] == pinned
    assert hashlib.sha256(raw).hexdigest() == pinned
    panel: object = json.loads(raw)
    assert isinstance(panel, dict)
    assert (panel["scope"], panel["result"]) == ("historical_frozen_panel", "exact_match")
    assert panel["release_commit"] == "06bcc91d52dd7638e85b205fec52fe2cc49ced52"
    assert (panel["sequences"], panel["directions"]) == (15, {"forward": 15, "reverse": 15})
    assert (panel["observations"], panel["compared_fields"]) == (372, 1424)
    assert panel["fields_by_kind"] == {"idx": 372, "ll": 372, "total": 372, "w": 208, "margin": 100}
    assert sum(panel["fields_by_kind"].values()) == panel["compared_fields"]
    assert panel["mismatches"] == 0
    assert panel["scientific_approval"] is False


def test_historical_panel_tamper_rejected(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    (root / "hardware_verification.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        read_inventory(root)


def test_missing_historical_panel_rejected(tmp_path: Path) -> None:
    root = _copy(tmp_path)
    (root / "hardware_verification.json").unlink()
    with pytest.raises(FileNotFoundError):
        read_inventory(root)


def test_cannot_promote_current_hardware_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    manifest["hardware_verification"] = "exact_match"
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="hardware verification must be pending"):
        read_inventory(root)


def _record(root: Path) -> dict[str, object]:
    loaded: object = json.loads((root / "verification.json").read_bytes())
    assert isinstance(loaded, dict)
    return {str(k): v for k, v in loaded.items()}


def _repin_record(monkeypatch: pytest.MonkeyPatch, root: Path, record: Mapping[str, object]) -> None:
    data = json.dumps(record, indent=2).encode("utf-8")
    (root / "verification.json").write_bytes(data)
    manifest = _manifest(root)
    manifest["verification_sha256"] = hashlib.sha256(data).hexdigest()
    _repin(monkeypatch, root, manifest)


def test_current_record_is_unmeasured_and_not_inherited() -> None:
    record = _record(RESULTS)
    panel: object = json.loads((RESULTS / "hardware_verification.json").read_bytes())
    assert isinstance(panel, dict)
    assert panel["result"] == "exact_match"
    assert record["scope"] == "frozen_panel_capture"
    assert record["result"] == "pending_hardware_verification"
    assert record["comparison_performed"] is False
    for key in ("dispatches", "observations", "compared_fields"):
        assert type(record[key]) is int
        assert record[key] == 0
    assert record["mismatches"] is None
    assert record["idle_confirmed"] is True
    assert record["general_hardware_equivalence"] is False
    assert record["scientific_approval"] is False


def test_source_digests_are_hashes_of_source_bytes() -> None:
    sources = _record(RESULTS)["source_sha256"]
    assert isinstance(sources, dict)
    assert len(sources) == 9
    assert all(len(digest) == 64 for digest in sources.values())
    model = Path(reports.__file__).with_name("model.py")
    assert sources["model.py"] == hashlib.sha256(model.read_bytes()).hexdigest()
    for name, digest in sources.items():
        assert Path(name).name == name
        source = Path(reports.__file__).with_name(name)
        assert digest == hashlib.sha256(source.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", ["verification.json", "evidence.svg"])
def test_tampered_verification_artifacts_rejected(tmp_path: Path, name: str) -> None:
    root = _copy(tmp_path)
    with (root / name).open("ab") as handle:
        handle.write(b" ")
    with pytest.raises(ValueError, match="digest mismatch"):
        read_inventory(root)


def test_cannot_promote_scientific_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    manifest["scientific_review"] = "scientific_review_pass"
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="scientific review"):
        read_inventory(root)


def test_source_drift_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    record = _record(root)
    sources = record["source_sha256"]
    assert isinstance(sources, dict)
    sources["model.py"] = "0" * 64
    _repin_record(monkeypatch, root, record)
    with pytest.raises(ValueError, match="digest"):
        read_inventory(root)


def test_inherited_compared_fields_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    record = _record(root)
    record["compared_fields"] = 1424
    _repin_record(monkeypatch, root, record)
    with pytest.raises(ValueError, match="compared_fields must be zero"):
        read_inventory(root)


def test_incomplete_claims_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    manifest["claims"] = {"scorer": ["numerics"]}
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="^claims must contain 15 non-empty groups$"):
        read_inventory(root)


@pytest.mark.parametrize("extra", [False, True])
def test_claim_tables_match_exactly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: bool) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    claims = manifest["claims"]
    assert isinstance(claims, dict)
    group = claims["position_and_prefix_sensitivity"]
    assert isinstance(group, list)
    if extra:
        group.append("unlisted_table")
    else:
        assert sum("site_ranks" in v for v in claims.values()) == 1
        group.remove("site_ranks")
    assert len(claims) == 15
    assert all(isinstance(v, list) and v for v in claims.values())
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="^claims do not cover the tables exactly$"):
        read_inventory(root)


def test_empty_claim_group_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    claims = manifest["claims"]
    assert isinstance(claims, dict)
    moved, receiver = claims["scorer"], claims["contextual_equivalence"]
    assert isinstance(moved, list) and isinstance(receiver, list)
    covered = {s for v in claims.values() for s in v}
    receiver.extend(moved)
    claims["scorer"] = []
    assert len(claims) == 15
    assert sum(not v for v in claims.values()) == 1
    assert {s for v in claims.values() for s in v} == covered
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="^claims must contain 15 non-empty groups$"):
        read_inventory(root)


def test_row_count_mismatch_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _copy(tmp_path)
    manifest = _manifest(root)
    tables = manifest["tables"]
    assert isinstance(tables, list)
    tables[0]["rows"] += 1
    _repin(monkeypatch, root, manifest)
    with pytest.raises(ValueError, match="bad shape"):
        read_inventory(root)


def test_path_outside_root_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x")
    digest = hashlib.sha256(b"x").hexdigest()
    with pytest.raises(ValueError, match="untrusted file"):
        reports._read(root, "../outside.bin", digest)
    (root / "inside.bin").write_bytes(b"x")
    assert reports._read(root, "inside.bin", digest) == b"x"


def test_directory_is_not_a_regular_file(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    with pytest.raises(ValueError, match="untrusted file"):
        reports._read(tmp_path, "sub", "0" * 64)


def _toy() -> Inventory:
    rows = (
        {"a": "1", "b": "x", "c": ""},
        {"a": "2", "b": "x", "c": ""},
        {"a": "3", "b": "y", "c": ""},
    )
    return Inventory({"t": rows}, {}, {})


def test_one_selects_exact_unique_match() -> None:
    inventory = _toy()
    assert inventory.one("t", a="2")["b"] == "x"
    assert inventory.one("t", b="y", c="")["a"] == "3"


@pytest.mark.parametrize(
    ("name", "match"),
    [
        ("missing", {"a": "1"}),
        ("t", {}),
        ("t", {"zzz": "1"}),
        ("t", {"a": "9"}),
        ("t", {"b": "x"}),
        ("t", {"a": "01"}),
    ],
)
def test_one_rejects_malformed_selectors(name: str, match: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="selector|unknown"):
        _toy().one(name, **match)


def test_check_input_fails_closed(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"abc")
    good = hashlib.sha256(b"abc").hexdigest()
    inventory = Inventory({}, {}, {"k": good, "bad": "0" * 64})
    inventory.check_input("k", payload)
    with pytest.raises(ValueError, match="mismatch"):
        inventory.check_input("bad", payload)
    with pytest.raises(ValueError, match="unknown input"):
        inventory.check_input("absent", payload)
    with pytest.raises(ValueError, match="mismatch"):
        read_inventory(RESULTS).check_input("donor_scores", payload)


_CSV = b'\xef\xbb\xbfkey,label,extra\r\nk2,"a,b",\r\nk1,plain,7\r\n'
_DIGEST = hashlib.sha256(_CSV).hexdigest()


def test_verified_csv_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_bytes(_CSV)
    table = Inventory({}, {}, {"k": _DIGEST}).read_csv("k", path)
    assert table.digest == _DIGEST
    assert [tuple(row.items()) for row in table.rows] == [
        (("key", "k2"), ("label", "a,b"), ("extra", "")),
        (("key", "k1"), ("label", "plain"), ("extra", "7")),
    ]
    with pytest.raises(TypeError):
        cast(MutableMapping[str, str], table.rows[0])["key"] = "z"


def test_verified_csv_rechecks_identity(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_bytes(_CSV)
    inventory = Inventory({}, {}, {"k": _DIGEST})
    table = inventory.read_csv("k", path)
    path.write_bytes(_CSV.replace(b"plain", b"other"))
    assert inventory.read_csv("k", table) is table
    assert table.rows[1]["label"] == "plain"
    with pytest.raises(ValueError, match="input digest mismatch"):
        inventory.read_csv("k", path)
    with pytest.raises(ValueError, match="input digest mismatch"):
        Inventory({}, {}, {"k": "0" * 64}).read_csv("k", table)
    with pytest.raises(ValueError, match="input digest mismatch"):
        Inventory({}, {}, {"k": _DIGEST, "other": _DIGEST}).read_csv("other", table)
    with pytest.raises(ValueError, match="unknown input"):
        inventory.read_csv("absent", tmp_path / "missing.csv")


def test_verified_csv_hash_before_decode(tmp_path: Path) -> None:
    path = tmp_path / "t.csv"
    path.write_bytes(b"\xff\xfe\x80")
    with pytest.raises(ValueError, match="input digest mismatch"):
        Inventory({}, {}, {"k": "0" * 64}).read_csv("k", path)


@pytest.mark.parametrize(
    "payload",
    [b"a,a\r\n1,2\r\n", b"a,\r\n1,2\r\n", b"", b"a,b\r\n1\r\n"],
    ids=["duplicate_name", "blank_name", "missing_header", "ragged_row"],
)
def test_verified_csv_shape(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "t.csv"
    path.write_bytes(payload)
    inventory = Inventory({}, {}, {"k": hashlib.sha256(payload).hexdigest()})
    with pytest.raises(ValueError, match="bad header|bad shape"):
        inventory.read_csv("k", path)


def test_unknown_binary_input_precedes_io(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown input"):
        Inventory({}, {}, {}).check_input("absent", tmp_path / "missing.bin")


def test_table_type_hints_resolve() -> None:
    assert get_type_hints(Inventory)["tables"] == Mapping[str, tuple[reports.Row, ...]]
    assert get_type_hints(reports.InputTable)["rows"] == tuple[reports.Row, ...]
