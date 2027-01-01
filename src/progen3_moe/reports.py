"""Digest-chained aggregate tables: exact bytes are hashed, then parsed."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from progen3_moe import artifacts
from progen3_moe.artifacts import CsvLayoutError, InputTable, Row

__all__ = ["CsvLayoutError", "InputTable", "Inventory", "Row", "read_inventory"]

_MANIFEST_SHA256 = "9acb3cd5dc8ae3a0de5849b798c449d7768e0b8e33f238f8b1eeaeb97bb47fd9"
_CONFIG_SHA256 = "a886bb07440331fb5eb523dac1e9d30256d9944167e353153204a918bdcea892"
_SOURCES = ("baseline", "context", "fold", "precision", "confounds", "controls")
_REVIEWS = ("historical_review_pass",) * 3 + (
    "scoped_retrospective_pass",
    "scoped_diagnostic_pass",
    "scoped_recovery_pass",
)
_SOURCE_FILES = (
    "__init__.py",
    "artifacts.py",
    "attribution.py",
    "diagnostics.py",
    "model.py",
    "replay.py",
    "routing.py",
    "scoring.py",
    "types.py",
)
_HARDWARE = "pending_hardware_verification"
_SCIENTIFIC = "scoped_retrospective_and_diagnostic_review"
_TABLE_COUNT = 46
_CLAIM_COUNT = 15
_INPUT_COUNT = 19


@dataclass(frozen=True, slots=True)
class Inventory:
    """Tables keyed by filename stem, source review states, pinned input digests, verified statuses."""

    tables: Mapping[str, tuple[Row, ...]]
    reviews: Mapping[str, str]
    inputs: Mapping[str, str]
    hardware_verification: str = "unverified"
    scientific_review: str = "unverified"

    def __post_init__(self) -> None:
        if not all(isinstance(rows, tuple) for rows in self.tables.values()):
            raise ValueError("tables must map to tuples of rows")

    def _pin(self, key: str) -> str:
        if key not in self.inputs:
            raise ValueError(f"unknown input: {key!r}")
        return self.inputs[key]

    def check_input(self, key: str, path: Path) -> None:
        """Require SHA-256 of the file at ``path`` to equal the pinned digest of ``key``."""
        pin = self._pin(key)
        if artifacts.sha256(path) != pin:
            raise ValueError(f"input digest mismatch: {key!r}")

    def read_csv(self, key: str, source: Path | InputTable) -> InputTable:
        """Parse the pinned CSV of ``key`` from one read of ``source``, or re-verify a parsed table."""
        pin = self._pin(key)
        if isinstance(source, InputTable):
            if source.key != key or source.digest != pin:
                raise ValueError(f"input digest mismatch: {key!r}")
            return source
        return InputTable(key, pin, source.read_bytes())

    def one(self, name: str, **match: str) -> Row:
        """Return the unique row of table ``name`` whose columns equal ``match`` exactly."""
        if name not in self.tables:
            raise ValueError(f"unknown table: {name!r}")
        rows = self.tables[name]
        if not match:
            raise ValueError("selector is empty")
        if not rows or not set(match) <= set(rows[0]):
            raise ValueError(f"unknown column in selector for {name!r}")
        hits = [row for row in rows if all(row[k] == v for k, v in match.items())]
        if len(hits) != 1:
            raise ValueError(f"selector matched {len(hits)} rows in {name!r}")
        return hits[0]


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("expected string")
    return value


def _count(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("expected integer")
    return value


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("expected array")
    return list(value)


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("expected object")
    return {_text(k): v for k, v in value.items()}


def _get(obj: Mapping[str, object], key: str) -> object:
    if key not in obj:
        raise ValueError(f"missing field: {key!r}")
    return obj[key]


def _read(root: Path, name: str, digest: str) -> bytes:
    base = root.resolve(strict=True)
    target = (base / name).resolve(strict=True)
    if not target.is_relative_to(base) or not target.is_file():
        raise ValueError(f"untrusted file: {name!r}")
    data = target.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"digest mismatch: {name!r}")
    return data


def _require(obj: Mapping[str, object], key: str, expected: object, message: str) -> None:
    value = _get(obj, key)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(message)


def _check_sources(digests: object) -> None:
    pins = {k: _text(v) for k, v in _object(digests).items()}
    if set(pins) != set(_SOURCE_FILES):
        raise ValueError("unexpected source file set")
    for filename in _SOURCE_FILES:
        _read(Path(__file__).parent, filename, pins[filename])


def _check_verification(root: Path, manifest: Mapping[str, object], historical: Mapping[str, object]) -> None:
    _read(root, "evidence.svg", _text(_get(manifest, "figure_sha256")))
    record = _object(json.loads(_read(root, "verification.json", _text(_get(manifest, "verification_sha256")))))
    _require(record, "scope", "frozen_panel_capture", "unexpected verification scope")
    _require(record, "result", _HARDWARE, "verification result must be pending")
    _require(record, "comparison_performed", False, "comparison must not be performed")
    for key in ("dispatches", "observations", "compared_fields"):
        _require(record, key, 0, f"{key} must be zero")
    _require(record, "mismatches", None, "mismatches must be unmeasured")
    _require(record, "idle_confirmed", True, "idle must be confirmed")
    for key in ("panel_sha256", "oracle_sha256"):
        _require(record, key, _text(_get(historical, key)), f"{key} differs from the historical record")
    _require(record, "general_hardware_equivalence", False, "hardware equivalence must not be claimed")
    _require(record, "scientific_approval", False, "scientific approval must not be claimed")
    _require(record, "config_sha256", _CONFIG_SHA256, "unexpected config digest")
    _check_sources(_get(record, "source_sha256"))


def read_inventory(root: Path) -> Inventory:
    """Verify manifest, records, provenance, sources and table digests under ``root``, then parse them."""
    manifest = _object(json.loads(_read(root, "manifest.json", _MANIFEST_SHA256)))
    schema = _get(manifest, "schema")
    if schema != 1 or isinstance(schema, bool):
        raise ValueError("unsupported schema")
    hardware = _text(_get(manifest, "hardware_verification"))
    if hardware != _HARDWARE:
        raise ValueError("hardware verification must be pending")
    scientific = _text(_get(manifest, "scientific_review"))
    if scientific != _SCIENTIFIC:
        raise ValueError("scientific review must be scoped retrospective and diagnostic")
    if _get(manifest, "numerical_capture") != "complete":
        raise ValueError("numerical capture must be complete")
    historical_digest = _text(_get(manifest, "historical_panel_sha256"))
    historical = _object(json.loads(_read(root, "hardware_verification.json", historical_digest)))
    _check_verification(root, manifest, historical)
    provenance_digest = _text(_get(manifest, "provenance_sha256"))
    provenance = _object(json.loads(_read(root, "provenance.json", provenance_digest)))

    sources = _object(_get(provenance, "sources"))
    reviews = {k: _text(_get(_object(v), "review")) for k, v in sources.items()}
    if tuple(reviews) != _SOURCES or tuple(reviews.values()) != _REVIEWS:
        raise ValueError("unexpected source review states")
    inputs = {k: _text(v) for k, v in _object(_get(provenance, "inputs")).items()}
    if len(inputs) != _INPUT_COUNT:
        raise ValueError("unexpected input count")

    entries = [_object(e) for e in _list(_get(manifest, "tables"))]
    if len(entries) != _TABLE_COUNT:
        raise ValueError("unexpected table count")
    tables: dict[str, tuple[Row, ...]] = {}
    for entry in entries:
        name = _text(_get(entry, "file"))
        stem = Path(name).stem
        if name != f"{stem}.csv" or stem in tables:
            raise ValueError(f"bad or repeated table name: {name!r}")
        known = [_text(s) for s in _list(_get(entry, "sources"))]
        if not known or not set(known) <= set(sources):
            raise ValueError(f"unknown source in {name!r}")
        data = _read(root, name, _text(_get(entry, "sha256")))
        tables[stem] = artifacts.csv_rows(data, _count(_get(entry, "rows")), name)

    claims = _object(_get(manifest, "claims"))
    lists = [_list(v) for v in claims.values()]
    if len(lists) != _CLAIM_COUNT or not all(lists):
        raise ValueError("claims must contain 15 non-empty groups")
    covered = {_text(s) for v in lists for s in v}
    if covered != set(tables):
        raise ValueError("claims do not cover the tables exactly")
    return Inventory(
        MappingProxyType(tables),
        MappingProxyType(reviews),
        MappingProxyType(inputs),
        hardware,
        scientific,
    )
