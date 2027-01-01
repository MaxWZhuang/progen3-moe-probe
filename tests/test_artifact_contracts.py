from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from progen3_moe.artifacts import (
    FilePin,
    ModelPins,
    checked_tensor,
    read_arrays,
    read_pins,
    sha256,
    verify_file,
)

ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
REV = "21a54f71fbdec67fbb7021993831c070db93a381"


def _model(files: list[object]) -> dict[str, object]:
    return {
        "repo": "org/model",
        "revision": REV,
        "storage_dtype": "torch.bfloat16",
        "parameters": 10,
        "tensors": 2,
        "files": files,
    }


def _entry(path: str = "a.bin") -> dict[str, object]:
    return {"path": path, "size": 3, "sha256": ABC}


def _write(tmp_path: Path, payload: object) -> Path:
    target = tmp_path / "pins.json"
    target.write_text(json.dumps(payload), encoding="utf-8")
    return target


def test_sha256_known_answer(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"abc")
    assert sha256(tmp_path / "a.bin") == ABC


def test_verify_file_accepts_and_rejects(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.bin").write_bytes(b"abc")
    got = verify_file(tmp_path, FilePin("sub/a.bin", 3, ABC))
    assert got == (tmp_path / "sub" / "a.bin").resolve()
    with pytest.raises(ValueError, match="size"):
        verify_file(tmp_path, FilePin("sub/a.bin", 4, ABC))
    with pytest.raises(ValueError, match="digest"):
        verify_file(tmp_path, FilePin("sub/a.bin", 3, "0" * 64))
    with pytest.raises(FileNotFoundError):
        verify_file(tmp_path, FilePin("missing.bin", 3, ABC))


def test_verify_file_rejects_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"abc")
    try:
        (root / "link.bin").symlink_to(outside)
    except OSError:
        original = Path.resolve
        target = outside.resolve()

        def resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "link.bin":
                return target
            return original(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", resolve)
    with pytest.raises(ValueError, match="escapes"):
        verify_file(root, FilePin("link.bin", 3, ABC))


@pytest.mark.parametrize(
    "path",
    [
        "",
        ".",
        "..",
        "../a",
        "a/../b",
        "a/./b",
        "a//b",
        "a/",
        "/a",
        "\\a",
        "a\\b",
        "Z:a",
        "Z:/a",
        "a:b",
        "//host/share/a",
        "a.",
        "a /b",
    ],
)
def test_file_pin_rejects_bad_paths(path: str) -> None:
    with pytest.raises(ValueError):
        FilePin(path, 3, ABC)


@pytest.mark.parametrize("digest", [ABC.upper(), ABC[:-1], "g" * 64, ""])
def test_file_pin_rejects_bad_digest(digest: str) -> None:
    with pytest.raises(ValueError):
        FilePin("a.bin", 3, digest)


@pytest.mark.parametrize("size", [-1, True])
def test_file_pin_rejects_bad_size(size: int) -> None:
    with pytest.raises(ValueError):
        FilePin("a.bin", size, ABC)


def test_model_pins_rejects_duplicates() -> None:
    pin = FilePin("a.bin", 3, ABC)
    other = FilePin("A.BIN", 3, ABC)
    with pytest.raises(ValueError, match="duplicate"):
        ModelPins("r", REV, "d", 1, 1, (pin, other))
    with pytest.raises(ValueError):
        ModelPins("r", REV, "d", 1, 1, ())


def test_read_pins_round_trip(tmp_path: Path) -> None:
    pins = read_pins(_write(tmp_path, _model([_entry("x/a.bin"), _entry("b.bin")])))
    assert pins.files == (FilePin("x/a.bin", 3, ABC), FilePin("b.bin", 3, ABC))
    assert (pins.parameters, pins.tensors, pins.revision) == (10, 2, REV)
    assert dataclasses.is_dataclass(pins)


def test_read_pins_rejects_duplicate_json_key(tmp_path: Path) -> None:
    target = tmp_path / "pins.json"
    target.write_text('{"repo": "a", "repo": "b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_pins(target)


def test_read_pins_rejects_field_errors(tmp_path: Path) -> None:
    extra = _model([_entry()]) | {"default_dir": "x"}
    missing = _model([_entry()])
    del missing["tensors"]
    file_extra = _model([_entry() | {"bytes": 3}])
    bad_path = _model([_entry("../a")])
    wrong_type = _model([_entry()]) | {"parameters": "10"}
    not_list = _model([]) | {"files": {}}
    for payload in (extra, missing, file_extra, bad_path, wrong_type, not_list):
        with pytest.raises(ValueError):
            read_pins(_write(tmp_path, payload))


def test_committed_pins_values() -> None:
    root = Path(__file__).resolve().parents[1]
    pins = read_pins(root / "configs" / "progen3_339m_pins.json")
    assert pins.repo == "Profluent-Bio/progen3-339m"
    assert pins.revision == REV
    assert (pins.parameters, pins.tensors) == (339245568, 175)
    assert {f.path: f.size for f in pins.files} == {
        "config.json": 1251,
        "generation_config.json": 132,
        "model.safetensors": 678511536,
    }
    assert [f.sha256[:8] for f in pins.files] == ["474cec66", "d364e7a9", "10aa34ce"]


def test_read_arrays_exact(tmp_path: Path) -> None:
    target = tmp_path / "a.npz"
    np.savez(target, x=np.arange(6, dtype=np.float64).reshape(2, 3), y=np.zeros(2, "i8"))
    specs = {"x": ((2, 3), "float64"), "y": ((2,), "int64")}
    out = read_arrays(target, specs)
    assert np.array_equal(out["x"], np.arange(6.0).reshape(2, 3))
    assert out["y"].dtype == np.int64
    with pytest.raises(ValueError, match="shape"):
        read_arrays(target, {**specs, "x": ((3, 2), "float64")})
    with pytest.raises(ValueError, match="dtype"):
        read_arrays(target, {**specs, "x": ((2, 3), "float32")})
    with pytest.raises(ValueError, match="names"):
        read_arrays(target, {"x": specs["x"]})
    with pytest.raises(ValueError, match="names"):
        read_arrays(target, {**specs, "z": ((1,), "float64")})


def test_read_arrays_rejects_object_and_non_archive(tmp_path: Path) -> None:
    target = tmp_path / "o.npz"
    np.savez(target, x=np.array([None, 1], dtype=object))
    with pytest.raises(ValueError):
        read_arrays(target, {"x": ((2,), "object")})
    plain = tmp_path / "p.npy"
    np.save(plain, np.zeros(2))
    with pytest.raises(ValueError, match="npz"):
        read_arrays(plain, {"x": ((2,), "float64")})


def test_checked_tensor() -> None:
    value = torch.zeros(2, 3, dtype=torch.float64)
    assert checked_tensor(value, (2, 3), torch.float64) is value
    with pytest.raises(ValueError):
        checked_tensor(value, (3, 2), torch.float64)
    with pytest.raises(ValueError):
        checked_tensor(value, (2, 3), torch.float32)
