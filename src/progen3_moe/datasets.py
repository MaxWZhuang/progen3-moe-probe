"""Panel loaders, coordinate maps and reference-sequence validation."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from progen3_moe.artifacts import InputTable, csv_rows
from progen3_moe.types import FloatArray, IntArray

__all__ = [
    "Assay",
    "FoldPanel",
    "FoldRow",
    "Reference",
    "domain",
    "domain_masks",
    "domain_position",
    "global_identity",
    "precursor_position",
    "read_folds",
    "read_references",
    "validate_references",
    "well_folded",
]

_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")
_PRECURSOR_LENGTH = 448
_SITE_FIRST = 228
_SITE_LAST = 282
_SITE_SHIFT = 226
_G_DOMAIN = (2, 166)
_HVR = (167, 188)
_INTERFACE_CUTOFF = 5.0
_DDG_CUTOFF = 0.5
_STD_CUTOFF = 0.5

_SUBPANELS = ("GA98_L45X", "GB98_T25X", "GB98_T25I_L20X")
_CANONICAL_ORDER = ("GB98_T25X", "GB98_T25I_L20X", "GA98_L45X")
_CONSTRUCTS = {"GA98_L45X": (7, 53), "GB98_T25X": (0, 56), "GB98_T25I_L20X": (0, 54)}
_BRIDGES = (("GA98_L45Y", "GB98_T25T"), ("GB98_T25I", "GB98-T25I_L20L"))
_FOLDED_CUTOFF = 0.25
_SUM_TOLERANCE = 0.02 + 1e-9
_ROWS = 60
_PER_SUBPANEL = 20
_CONTROLS = 2
_CONTROL_SITE = (44, "Y")
_RECORD_PREFIX = {
    "GA98_L45X": "2LHC.pdb_",
    "GB98_T25X": "2LHD.pdb_",
    "GB98_T25I_L20X": "2LHG.pdb_",
}
_PANEL_HEADER = (
    "subpanel",
    "variant_label",
    "sequence_56aa",
    "V_3alpha",
    "V_4beta_alpha",
    "V_U",
    "megascale_dG_u_kcal_mol",
    "megascale_record_id",
)
_CONTROL_HEADER = ("control_id", "sequence_56aa", "V_3alpha", "V_4beta_alpha", "V_U")

_WT_LENGTH = 188
_PANEL_SIZE = 25
_LENGTH_RANGE = (101, 505)
_SOURCE_ACCESSION = "P01116"
_SOURCE_PFAM = "PF00071"
_SOURCE_INTERPRO = frozenset(
    {"IPR001806", "IPR020849", "IPR003578", "IPR005225", "IPR027417"}
)
_IDENTITY_LIMIT = 0.30


@dataclass(frozen=True, slots=True)
class FoldRow:
    """Folded-state fractions (alpha, beta, unfolded) of one construct and its stability."""

    panel: str
    label: str
    sequence: str
    alpha: float
    beta: float
    unfolded: float
    stability: float
    construct: str

    def __post_init__(self) -> None:
        if len(self.sequence) != 56 or not _RESIDUES.issuperset(self.sequence):
            raise ValueError(f"{self.label}: sequence must be 56 canonical residues")
        if not self.construct or self.construct not in self.sequence:
            raise ValueError(f"{self.label}: construct must be a substring of sequence")
        fractions = (self.alpha, self.beta, self.unfolded)
        if not all(0.0 <= x <= 1.0 for x in fractions):
            raise ValueError(f"{self.label}: fractions must lie in [0, 1]")
        if abs(sum(fractions) - 1.0) > _SUM_TOLERANCE:
            raise ValueError(f"{self.label}: fractions must sum to 1 within 0.02")
        if not (math.isnan(self.stability) or math.isfinite(self.stability)):
            raise ValueError(f"{self.label}: stability must be finite or NaN")

    @property
    def preference(self) -> float:
        """beta/(alpha+beta) if round(alpha+beta, 9) >= 1/4, else NaN."""
        mass = self.alpha + self.beta
        return self.beta / mass if round(mass, 9) >= _FOLDED_CUTOFF else math.nan


@dataclass(frozen=True, slots=True)
class FoldPanel:
    """Panel rows, sequence-unique rows and separately held controls."""

    rows: tuple[FoldRow, ...]
    unique: tuple[FoldRow, ...]
    controls: tuple[FoldRow, ...]


@dataclass(frozen=True, slots=True)
class Reference:
    """Reference protein with family annotations."""

    accession: str
    sequence: str
    pfam: tuple[str, ...]
    interpro: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.accession or not self.sequence:
            raise ValueError("accession and sequence must be nonempty")


@dataclass(frozen=True, slots=True, eq=False)
class Assay:
    """Measured values with strictly positive finite standard errors."""

    values: FloatArray
    sigma: FloatArray

    def __post_init__(self) -> None:
        if self.values.shape != self.sigma.shape or self.values.size == 0:
            raise ValueError("values and sigma must share a nonempty shape")
        if not np.isfinite(self.values).all():
            raise ValueError("values must be finite")
        if not (np.isfinite(self.sigma) & (self.sigma > 0.0)).all():
            raise ValueError("sigma must be positive and finite")


def domain(precursor: str) -> str:
    """Construct M + precursor[227:282] of the 448-residue canonical precursor."""
    if len(precursor) != _PRECURSOR_LENGTH or not _RESIDUES.issuperset(precursor):
        raise ValueError("precursor must be 448 canonical residues")
    return "M" + precursor[_SITE_FIRST - 1 : _SITE_LAST]


def precursor_position(residue: int) -> int:
    """Map domain residue r in 2..56 to precursor site r + 226."""
    if not 2 <= residue <= _SITE_LAST - _SITE_SHIFT:
        raise ValueError(f"domain residue {residue} outside 2..56")
    return residue + _SITE_SHIFT


def domain_position(precursor_site: int) -> int:
    """Map precursor site s in 228..282 to domain residue s - 226."""
    if not _SITE_FIRST <= precursor_site <= _SITE_LAST:
        raise ValueError(f"precursor site {precursor_site} outside 228..282")
    return precursor_site - _SITE_SHIFT


def domain_masks(
    positions: IntArray, distance: FloatArray
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.bool_]]:
    """Masks (G-domain 2..166, HVR 167..188, G-domain sites with finite distance < 5)."""
    if positions.shape != distance.shape or positions.size == 0:
        raise ValueError("positions and distance must share a nonempty shape")
    if positions.min() < 1 or positions.max() > _HVR[1]:
        raise ValueError("positions must lie in 1..188")
    g_domain = (positions >= _G_DOMAIN[0]) & (positions <= _G_DOMAIN[1])
    hvr = (positions >= _HVR[0]) & (positions <= _HVR[1])
    interface = g_domain & np.isfinite(distance) & (distance < _INTERFACE_CUTOFF)
    return g_domain, hvr, interface


def well_folded(raw_ddg_f: FloatArray, binding_std: FloatArray) -> NDArray[np.bool_]:
    """Mask of raw ddG_f < 0.5 and binding_std < 0.5, with binding_std positive finite."""
    if raw_ddg_f.shape != binding_std.shape:
        raise ValueError("raw_ddg_f and binding_std must share a shape")
    if not (np.isfinite(binding_std) & (binding_std > 0.0)).all():
        raise ValueError("binding_std must be positive and finite")
    if not np.isfinite(raw_ddg_f).all():
        raise ValueError("raw_ddg_f must be finite")
    return (raw_ddg_f < _DDG_CUTOFF) & (binding_std < _STD_CUTOFF)


def _number(text: str, blank_nan: bool = False) -> float:
    if blank_nan and text.strip() in ("", "NA"):
        return math.nan
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"not a number: {text!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"not finite: {text!r}")
    return value


def _read_table(path: Path | InputTable, header: tuple[str, ...]) -> list[list[str]]:
    """Rows projected by name onto `header`; extra named columns are ignored."""
    if isinstance(path, InputTable):
        name, rows = path.key, path.rows
    else:
        name, rows = path.name, csv_rows(path.read_bytes(), None, path.name)
    if not rows or not all(column in rows[0] for column in header):
        raise ValueError(f"{name}: rows with a header containing {','.join(header)} are required")
    return [[row[column] for column in header] for row in rows]


def _panel_row(fields: list[str]) -> FoldRow:
    subpanel, label, sequence, alpha, beta, unfolded, stability, record = fields
    if subpanel not in _CONSTRUCTS:
        raise ValueError(f"unknown subpanel {subpanel!r}")
    value = _number(stability, blank_nan=True)
    if not math.isnan(value) and not record.startswith(_RECORD_PREFIX[subpanel]):
        raise ValueError(f"{label}: finite stability requires a {subpanel} record id")
    start, stop = _CONSTRUCTS[subpanel]
    return FoldRow(
        subpanel,
        label,
        sequence,
        _number(alpha),
        _number(beta),
        _number(unfolded),
        value,
        sequence[start:stop],
    )


def _control_row(fields: list[str]) -> FoldRow:
    label, sequence, alpha, beta, unfolded = fields
    return FoldRow(
        "control",
        label,
        sequence,
        _number(alpha),
        _number(beta),
        _number(unfolded),
        math.nan,
        sequence,
    )


def _merge(members: list[FoldRow]) -> FoldRow:
    stratum = min(members, key=lambda r: _SUBPANELS.index(r.panel))
    ordered = sorted(members, key=lambda r: (_CANONICAL_ORDER.index(r.panel), r.label))
    source = next((r for r in ordered if not math.isnan(r.stability)), None)
    return FoldRow(
        stratum.panel,
        stratum.label,
        stratum.sequence,
        stratum.alpha,
        stratum.beta,
        stratum.unfolded,
        math.nan if source is None else source.stability,
        stratum.construct if source is None else source.construct,
    )


def read_folds(panel: Path | InputTable, controls: Path | InputTable) -> FoldPanel:
    """Read panel and control tables from paths or verified input tables.

    Identical sequences are merged by canonical stability.
    """
    rows = tuple(_panel_row(f) for f in _read_table(panel, _PANEL_HEADER))
    held = tuple(_control_row(f) for f in _read_table(controls, _CONTROL_HEADER))
    if len(rows) != _ROWS or len(held) != _CONTROLS:
        raise ValueError(f"expected {_ROWS} panel rows and {_CONTROLS} controls")
    if any(sum(r.panel == s for r in rows) != _PER_SUBPANEL for s in _SUBPANELS):
        raise ValueError(f"each subpanel must hold {_PER_SUBPANEL} rows")
    if len({(r.panel, r.label) for r in rows}) != len(rows):
        raise ValueError("panel labels must be unique within a subpanel")
    if len({c.label for c in held}) != len(held):
        raise ValueError("control ids must be unique")
    site, residue = _CONTROL_SITE
    if any(c.sequence[site] != residue for c in held):
        raise ValueError(f"control sequences must carry {residue} at index {site}")
    if len({c.sequence for c in held}) != len(held):
        raise ValueError("control sequences must be unique")
    if not {c.sequence for c in held}.isdisjoint(r.sequence for r in rows):
        raise ValueError("control sequences must be disjoint from scanned sequences")
    groups: dict[str, list[FoldRow]] = {}
    for row in rows:
        groups.setdefault(row.sequence, []).append(row)
    shared = {frozenset(r.label for r in m) for m in groups.values() if len(m) > 1}
    if shared != {frozenset(pair) for pair in _BRIDGES}:
        raise ValueError("identical sequences must be exactly the two bridge pairs")
    for members in groups.values():
        lead = (members[0].alpha, members[0].beta, members[0].unfolded)
        if any((r.alpha, r.beta, r.unfolded) != lead for r in members):
            raise ValueError("bridged rows must carry identical fractions")
    unique = tuple(_merge(members) for members in groups.values())
    return FoldPanel(rows=rows, unique=unique, controls=held)


def _text(item: dict[str, object], key: str) -> str:
    value = item.get(key)
    if type(value) is not str:
        raise ValueError(f"field {key!r} must be a string")
    return value


def _texts(item: dict[str, object], key: str) -> tuple[str, ...]:
    value = item.get(key)
    if type(value) is not list or any(type(v) is not str for v in value):
        raise ValueError(f"field {key!r} must be a list of strings")
    return tuple(value)


def _reference(item: object) -> Reference:
    if type(item) is not dict:
        raise ValueError("each protein must be an object")
    accession = _text(item, "accession")
    sequence = _text(item, "sequence")
    length = item.get("length")
    if type(length) is not int:
        raise ValueError(f"{accession}: length must be an integer")
    if length != len(sequence):
        raise ValueError(f"{accession}: length does not match sequence")
    if _text(item, "sha256") != hashlib.sha256(sequence.encode("utf-8")).hexdigest():
        raise ValueError(f"{accession}: sha256 does not match sequence")
    return Reference(accession, sequence, _texts(item, "pfam"), _texts(item, "interpro"))


def read_references(path: Path) -> tuple[Reference, ...]:
    """Read the `proteins` array, requiring per-sequence length and sha256 agreement."""
    with path.open(encoding="utf-8") as handle:
        document: object = json.load(handle)
    if type(document) is not dict:
        raise ValueError("document must be an object")
    items = document.get("proteins")
    if type(items) is not list:
        raise ValueError("proteins must be an array")
    return tuple(_reference(item) for item in items)


def global_identity(a: str, b: str) -> float:
    """m/(m+e) for the global alignment minimising unit edits e, then maximising matches m."""
    if not a or not b:
        raise ValueError("sequences must be nonempty")
    radix = len(a) + len(b) + 1
    left = np.fromiter(map(ord, a), dtype=np.int64, count=len(a))
    right = np.fromiter(map(ord, b), dtype=np.int64, count=len(b))
    offset = np.arange(len(b) + 1, dtype=np.int64) * radix
    row = offset.copy()
    step = np.empty_like(row)
    for i, code in enumerate(left, 1):
        step[0] = i * radix
        diagonal = row[:-1] + np.where(right == code, -1, radix)
        step[1:] = np.minimum(row[1:] + radix, diagonal)
        row = np.minimum.accumulate(step - offset) + offset
    cost = int(row[-1])
    matches = -cost % radix
    edits = (cost + matches) // radix
    return matches / (matches + edits)


def validate_references(panel: Sequence[Reference], wt: str) -> tuple[float, float]:
    """Return (max pairwise identity, max identity to wt); both must be below 0.30."""
    if len(wt) != _WT_LENGTH:
        raise ValueError(f"wild type must have {_WT_LENGTH} residues")
    if len(panel) != _PANEL_SIZE or len({p.accession for p in panel}) != _PANEL_SIZE:
        raise ValueError(f"panel must hold {_PANEL_SIZE} unique accessions")
    low, high = _LENGTH_RANGE
    if any(not low <= len(p.sequence) <= high for p in panel):
        raise ValueError(f"sequence lengths must lie in {low}..{high}")
    if any(
        p.accession == _SOURCE_ACCESSION
        or _SOURCE_PFAM in p.pfam
        or not _SOURCE_INTERPRO.isdisjoint(p.interpro)
        for p in panel
    ):
        raise ValueError("panel overlaps the source protein family")
    within = max(global_identity(x.sequence, y.sequence) for x, y in combinations(panel, 2))
    against = max(global_identity(p.sequence, wt) for p in panel)
    if within >= _IDENTITY_LIMIT or against >= _IDENTITY_LIMIT:
        raise ValueError("identity must stay below 0.30")
    return within, against
