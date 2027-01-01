"""Pinned file digests and strict array loading."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch
    from jaxtyping import Shaped
    from numpy.typing import NDArray
    from torch import Tensor

_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"[0-9a-f]{40}")
Row = Mapping[str, str]

_FILE_KEYS = frozenset({"path", "size", "sha256"})
_MODEL_KEYS = frozenset(
    {"repo", "revision", "storage_dtype", "parameters", "tensors", "files"}
)


def _check_path(path: str) -> None:
    posix = PurePosixPath(path)
    windows = PureWindowsPath(path)
    if (
        not path
        or "\\" in path
        or ":" in path
        or posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or windows.root
        or posix.as_posix() != path
        or windows.as_posix() != path
        or any(p in ("", ".", "..") or p[-1] in ". " for p in path.split("/"))
    ):
        raise ValueError(f"non-canonical relative path: {path!r}")


def _check_count(name: str, value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class FilePin:
    """Relative path, exact byte size and lowercase SHA-256 of one file."""

    path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if type(self.path) is not str:
            raise ValueError("path must be a string")
        _check_path(self.path)
        if type(self.size) is not int or self.size < 0:
            raise ValueError("size must be a nonnegative integer")
        if type(self.sha256) is not str or not _SHA256.fullmatch(self.sha256):
            raise ValueError("sha256 must be 64 lowercase hex digits")


@dataclass(frozen=True, slots=True)
class ModelPins:
    """Repository revision, storage dtype, counts and pinned files."""

    repo: str
    revision: str
    storage_dtype: str
    parameters: int
    tensors: int
    files: tuple[FilePin, ...]

    def __post_init__(self) -> None:
        if type(self.repo) is not str or not self.repo:
            raise ValueError("repo must be a nonempty string")
        if type(self.revision) is not str or not _REVISION.fullmatch(self.revision):
            raise ValueError("revision must be 40 lowercase hex digits")
        if type(self.storage_dtype) is not str or not self.storage_dtype:
            raise ValueError("storage_dtype must be a nonempty string")
        _check_count("parameters", self.parameters)
        _check_count("tensors", self.tensors)
        if not self.files or not all(isinstance(f, FilePin) for f in self.files):
            raise ValueError("files must be a nonempty tuple of FilePin")
        names = [f.path.casefold() for f in self.files]
        if len(set(names)) != len(names):
            raise ValueError("duplicate file pins")


def sha256(path: Path) -> str:
    """Hex SHA-256 of the bytes of ``path``, read in bounded memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(root: Path, pin: FilePin) -> Path:
    """Resolve ``pin.path`` under ``root`` and match size and SHA-256 exactly."""
    base = root.resolve(strict=True)
    target = (base / pin.path).resolve(strict=True)
    if not target.is_relative_to(base):
        raise ValueError(f"path escapes root: {pin.path!r}")
    if not target.is_file():
        raise ValueError(f"not a regular file: {pin.path!r}")
    if target.stat().st_size != pin.size:
        raise ValueError(f"size mismatch: {pin.path!r}")
    if sha256(target) != pin.sha256:
        raise ValueError(f"digest mismatch: {pin.path!r}")
    return target


class CsvLayoutError(ValueError):
    """Bytes that are not a rectangular CSV table with unique nonempty header names."""


def csv_rows(data: bytes, count: int | None, name: str) -> tuple[Row, ...]:
    """Parse UTF-8 CSV ``data`` into immutable rows keyed by header, with ``count`` rows if given."""
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as text:
        try:
            reader = csv.reader(text, strict=True)
            header = tuple(next(reader, ()))
            if not header or "" in header or len(set(header)) != len(header):
                raise CsvLayoutError(f"bad header: {name!r}")
            body = tuple(reader)
        except csv.Error as err:
            raise CsvLayoutError(f"bad shape: malformed csv in {name!r}") from err
    if (count is not None and len(body) != count) or any(len(cells) != len(header) for cells in body):
        raise CsvLayoutError(f"bad shape: {name!r}")
    return tuple(MappingProxyType(dict(zip(header, cells, strict=True))) for cells in body)


@dataclass(frozen=True, slots=True, eq=False)
class InputTable:
    """Rows parsed from bytes whose SHA-256 equals ``digest``; the bytes are not retained."""

    key: str
    digest: str
    data: InitVar[bytes]
    rows: tuple[Row, ...] = field(init=False, repr=False)

    def __post_init__(self, data: bytes) -> None:
        if hashlib.sha256(data).hexdigest() != self.digest:
            raise ValueError(f"input digest mismatch: {self.key!r}")
        object.__setattr__(self, "rows", csv_rows(data, None, self.key))


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _fields(value: object, keys: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"expected object with exactly keys {sorted(keys)}")
    return value


def _str(fields: dict[str, object], key: str) -> str:
    value = fields[key]
    if type(value) is not str:
        raise ValueError(f"{key} must be a string")
    return value


def _int(fields: dict[str, object], key: str) -> int:
    value = fields[key]
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value


def _file_pin(value: object) -> FilePin:
    f = _fields(value, _FILE_KEYS)
    return FilePin(path=_str(f, "path"), size=_int(f, "size"), sha256=_str(f, "sha256"))


def read_pins(path: Path) -> ModelPins:
    """Parse a strict pin file; duplicate, missing or extra fields are errors."""
    text = path.read_text(encoding="utf-8")
    m = _fields(json.loads(text, object_pairs_hook=_object), _MODEL_KEYS)
    files = m["files"]
    if type(files) is not list:
        raise ValueError("files must be an array")
    return ModelPins(
        repo=_str(m, "repo"),
        revision=_str(m, "revision"),
        storage_dtype=_str(m, "storage_dtype"),
        parameters=_int(m, "parameters"),
        tensors=_int(m, "tensors"),
        files=tuple(_file_pin(f) for f in files),
    )


def read_arrays(
    path: Path, specs: Mapping[str, tuple[tuple[int, ...], str]]
) -> dict[str, NDArray[np.generic]]:
    """Load an archive without pickle; names, shapes and dtypes match ``specs``."""
    archive = np.load(path, allow_pickle=False)
    if type(archive) is not np.lib.npyio.NpzFile:
        raise ValueError("expected an npz archive")
    with archive:
        if len(set(archive.files)) != len(archive.files):
            raise ValueError("duplicate array names in archive")
        if set(archive.files) != set(specs):
            raise ValueError("archive names differ from specs")
        out: dict[str, NDArray[np.generic]] = {}
        for name, (shape, dtype) in specs.items():
            array = archive[name]
            if array.dtype.hasobject or array.dtype != np.dtype(dtype):
                raise ValueError(f"dtype mismatch: {name!r}")
            if array.shape != shape:
                raise ValueError(f"shape mismatch: {name!r}")
            out[name] = array
    return out


def checked_tensor(
    value: Shaped[Tensor, "*dims"], shape: tuple[int, ...], dtype: torch.dtype
) -> Shaped[Tensor, "*dims"]:
    """Return ``value`` if its shape and dtype equal the expectation exactly."""
    if tuple(value.shape) != shape or value.dtype != dtype:
        raise ValueError("tensor shape or dtype mismatch")
    return value
