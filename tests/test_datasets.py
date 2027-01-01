import hashlib
import json
from pathlib import Path

import numpy as np

_FIXTURES = Path(__file__).parent / "fixtures"


def _domain(precursor: str) -> str:
    """Initiator M prepended to precursor[227:282]."""
    return "M" + precursor[227:282]


def _synthetic_precursor(length: int) -> str:
    return "".join(chr(65 + (i % 20)) for i in range(length))


def test_gb1_mapping() -> None:
    fixture = json.loads((_FIXTURES / "coordinates.json").read_text(encoding="utf-8"))
    length: int = fixture["length"]
    precursor = _synthetic_precursor(length)
    assert len(precursor) == 448, f"precursor length {len(precursor)} != 448"

    domain = _domain(precursor)
    assert domain[0] == "M", "initiator is not M"
    assert len(domain) == fixture["domain_length"] == 56, f"domain length {len(domain)} != 56"
    digest = hashlib.sha256(domain.encode("ascii")).hexdigest()
    assert digest == fixture["synthetic_sha256"], "synthetic domain digest differs from frozen digest"

    pairs = np.asarray(fixture["mapping"], dtype=np.int64)
    assert pairs.shape == (55, 2), f"mapping shape {pairs.shape} != (55, 2)"
    source, target = pairs[:, 0], pairs[:, 1]
    assert np.unique(source).size == 55, "precursor coordinates are not distinct"
    assert np.unique(target).size == 55, "domain coordinates are not distinct"
    assert np.array_equal(source, np.arange(228, 283)), "precursor coordinates are not 228..282"
    assert np.array_equal(target - source, np.full(55, -226)), "coordinate offset is not -226 for every pair"
    assert not np.any(target == 1), "initiator coordinate 1 appears in the mapping"
    assert not np.any(source == 227), "initiator-adjacent precursor coordinate 227 appears in the mapping"

    precursor_codes = np.frombuffer(precursor.encode("ascii"), dtype=np.uint8)
    domain_codes = np.frombuffer(domain.encode("ascii"), dtype=np.uint8)
    forward = domain_codes[target - 1] == precursor_codes[source - 1]
    assert bool(forward.all()), "domain residue differs from precursor residue (precursor to domain)"
    inverse = np.empty(449, dtype=np.int64)
    inverse[target] = source
    backward = precursor_codes[inverse[target] - 1] == domain_codes[target - 1]
    assert bool(backward.all()), "precursor residue differs from domain residue (domain to precursor)"


def test_panel_counts() -> None:
    fixture = json.loads((_FIXTURES / "coordinates.json").read_text(encoding="utf-8"))
    assert fixture["single_count"] == 19 * 55, "single count is not 19 substitutions at 55 sites"

    original, unique, controls = fixture["panel_counts"]
    assert original == 60, f"original panel count {original} != 60"
    assert unique == 58, f"unique panel count {unique} != 58"
    assert controls == 2, f"independent control count {controls} != 2"

    assays = np.asarray(fixture["assay_counts"], dtype=np.int64)
    assert assays.shape == (15, 2), f"assay count shape {assays.shape} != (15, 2)"
    assert bool(np.all(assays[:, 0] > 0)), "an assay has an empty variant count"
    assert bool(np.all(assays[:, 1] > 0)), "an assay has an empty eligible site count"

    assert len(fixture["cohort_digest"]) == 64, "cohort digest is not 64 hex characters"
    int(fixture["cohort_digest"], 16)

    checks = fixture["diverse_checks"]
    assert checks["comparisons"] == 25, "comparison count differs from 25"
    assert checks["pairs"] == checks["comparisons"] * (checks["comparisons"] - 1) // 2 == 300, (
        "pair count differs from C(25, 2) = 300"
    )
    identity = np.asarray(fixture["max_identity"], dtype=np.float64)
    assert bool(np.all(identity < 0.30)), f"max identity {identity.tolist()} is not below 0.30 (nonhomology)"
