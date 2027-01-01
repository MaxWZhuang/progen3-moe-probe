import csv
import functools
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from progen3_moe.datasets import (
    Assay,
    FoldPanel,
    FoldRow,
    Reference,
    domain,
    domain_masks,
    domain_position,
    global_identity,
    precursor_position,
    read_folds,
    read_references,
    validate_references,
    well_folded,
)
from progen3_moe.reports import Inventory

_AA = "ACDEFGHIKLMNPQRSTVWY"
_PANEL_HEADER = [
    "subpanel",
    "variant_label",
    "sequence_56aa",
    "V_3alpha",
    "V_4beta_alpha",
    "V_U",
    "megascale_dG_u_kcal_mol",
    "megascale_record_id",
]
_CONTROL_HEADER = ["control_id", "sequence_56aa", "V_3alpha", "V_4beta_alpha", "V_U"]
_FRACTIONS = (
    ("0.5", "0.3", "0.2"),
    ("0.1", "0.1", "0.8"),
    ("0.0", "0.6", "0.4"),
    ("0.25", "0.0", "0.75"),
    ("0.2", "0.05", "0.75"),
)
_LABELS = {
    "GA98_L45X": ["GA98_L45Y"] + [f"GA98_L45_{k}" for k in range(19)],
    "GB98_T25X": ["GB98_T25T", "GB98_T25I"] + [f"GB98_T25_{k}" for k in range(18)],
    "GB98_T25I_L20X": ["GB98-T25I_L20L"] + [f"GB98_L20_{k}" for k in range(19)],
}
_BRIDGES = (("GA98_L45Y", "GB98_T25T"), ("GB98_T25I", "GB98-T25I_L20L"))
_PREFIX = {"GA98_L45X": "2LHC.pdb_", "GB98_T25X": "2LHD.pdb_", "GB98_T25I_L20X": "2LHG.pdb_"}


def _sequence(rng: random.Random) -> str:
    return "".join(rng.choices(_AA, k=56))


def _control_sequence(rng: random.Random) -> str:
    text = _sequence(rng)
    return text[:44] + "Y" + text[45:]


def _panel_rows() -> list[list[str]]:
    rng = random.Random(11)
    rows: list[list[str]] = []
    for subpanel, labels in _LABELS.items():
        for label in labels:
            index = len(rows)
            stability = f"{1.0 + 0.1 * index:.1f}"
            fractions = _FRACTIONS[index % len(_FRACTIONS)]
            rows.append(
                [
                    subpanel,
                    label,
                    _sequence(rng),
                    *fractions,
                    stability,
                    f"{_PREFIX[subpanel]}{index}",
                ]
            )
    by_label = {r[1]: r for r in rows}
    for source, target in _BRIDGES:
        by_label[target][2:6] = by_label[source][2:6]
    by_label["GB98_T25I"][6:8] = ["", ""]
    by_label["GA98_L45_3"][6:8] = ["NA", ""]
    return rows


def _control_rows() -> list[list[str]]:
    rng = random.Random(23)
    return [
        ["CTRL_A", _control_sequence(rng), "0.5", "0.3", "0.2"],
        ["CTRL_B", _control_sequence(rng), "0.1", "0.1", "0.8"],
    ]


def _write(
    path: Path, header: list[str], rows: list[list[str]], encoding: str = "utf-8-sig"
) -> None:
    with path.open("w", encoding=encoding, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _pair(
    directory: Path,
    rows: list[list[str]] | None = None,
    controls: list[list[str]] | None = None,
    header: list[str] | None = None,
    control_header: list[str] | None = None,
) -> tuple[Path, Path]:
    panel = directory / "panel.csv"
    held = directory / "controls.csv"
    _write(panel, header or _PANEL_HEADER, _panel_rows() if rows is None else rows)
    _write(
        held,
        control_header or _CONTROL_HEADER,
        _control_rows() if controls is None else controls,
    )
    return panel, held


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory) -> FoldPanel:
    panel, held = _pair(tmp_path_factory.mktemp("frozen"))
    panel.chmod(0o444)
    held.chmod(0o444)
    return read_folds(panel, held)


def _base_row() -> FoldRow:
    sequence = (_AA * 3)[:56]
    return FoldRow("GB98_T25X", "v", sequence, 0.5, 0.3, 0.2, 1.0, sequence)


def _precursor() -> str:
    return (_AA * 23)[:448]


def test_domain_is_start_residue_plus_precursor_slice() -> None:
    precursor = _precursor()
    construct = domain(precursor)
    assert construct == "M" + precursor[227:282]
    assert len(construct) == 56
    assert construct[1] == precursor[227]
    assert construct[-1] == precursor[281]


@pytest.mark.parametrize("length", [0, 447, 449])
def test_domain_rejects_noncanonical_length(length: int) -> None:
    with pytest.raises(ValueError):
        domain((_AA * 30)[:length])


def test_domain_rejects_noncanonical_residue() -> None:
    with pytest.raises(ValueError):
        domain("X" + _precursor()[1:])


def test_position_maps_are_bidirectional_bijections() -> None:
    assert precursor_position(2) == 228
    assert precursor_position(56) == 282
    assert domain_position(228) == 2
    assert domain_position(282) == 56
    assert all(domain_position(precursor_position(r)) == r for r in range(2, 57))
    assert all(precursor_position(domain_position(s)) == s for s in range(228, 283))


@pytest.mark.parametrize("residue", [-1, 0, 1, 57, 228])
def test_precursor_position_rejects_invalid(residue: int) -> None:
    with pytest.raises(ValueError):
        precursor_position(residue)


@pytest.mark.parametrize("site", [0, 1, 2, 227, 283, 448])
def test_domain_position_rejects_invalid(site: int) -> None:
    with pytest.raises(ValueError):
        domain_position(site)


def test_domain_masks_boundaries_and_interface() -> None:
    positions = np.arange(1, 189, dtype=np.int64)
    distance = np.full(188, 3.0)
    distance[9] = 5.0
    distance[19] = np.nan
    distance[29] = 4.999
    distance[169] = 1.0
    distance[0] = 1.0
    g_domain, hvr, interface = domain_masks(positions, distance)
    assert int(g_domain.sum()) == 165 and not g_domain[0] and g_domain[1]
    assert g_domain[165] and not g_domain[166]
    assert int(hvr.sum()) == 22 and hvr[166] and hvr[187] and not hvr[165]
    assert not (g_domain & hvr).any()
    assert int(interface.sum()) == 163
    assert not interface[9] and not interface[19] and interface[29]
    assert not interface[169] and not interface[0]


@pytest.mark.parametrize("bad", [0, 189, -3])
def test_domain_masks_reject_out_of_range_positions(bad: int) -> None:
    positions = np.array([5, bad], dtype=np.int64)
    with pytest.raises(ValueError):
        domain_masks(positions, np.array([1.0, 1.0]))


def test_domain_masks_reject_empty_and_mismatched() -> None:
    with pytest.raises(ValueError):
        domain_masks(np.empty(0, dtype=np.int64), np.empty(0))
    with pytest.raises(ValueError):
        domain_masks(np.array([5, 6], dtype=np.int64), np.array([1.0]))


def test_well_folded_thresholds_are_strict() -> None:
    raw = np.array([0.49, 0.5, -1.0, 0.1, 0.2])
    std = np.array([0.1, 0.1, 0.5, 0.49, 0.3])
    assert well_folded(raw, std).tolist() == [True, False, False, True, True]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_well_folded_rejects_nonfinite_raw_ddg(bad: float) -> None:
    with pytest.raises(ValueError):
        well_folded(np.array([0.1, bad]), np.array([0.1, 0.1]))


@pytest.mark.parametrize("bad", [0.0, -0.1, np.nan, np.inf])
def test_well_folded_rejects_invalid_uncertainty(bad: float) -> None:
    with pytest.raises(ValueError):
        well_folded(np.array([0.1, 0.1]), np.array([0.1, bad]))


def test_well_folded_rejects_nan_energy_and_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        well_folded(np.array([np.nan]), np.array([0.1]))
    with pytest.raises(ValueError):
        well_folded(np.array([0.1, 0.2]), np.array([0.1]))


def test_assay_validates_construction() -> None:
    assay = Assay(np.array([1.0, -2.0]), np.array([0.1, 0.2]))
    assert assay.values.shape == assay.sigma.shape
    with pytest.raises(ValueError):
        Assay(np.array([1.0]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        Assay(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        Assay(np.array([1.0]), np.array([np.nan]))
    with pytest.raises(ValueError):
        Assay(np.array([np.nan]), np.array([0.1]))
    with pytest.raises(ValueError):
        Assay(np.empty(0), np.empty(0))


def test_assay_arrays_use_identity() -> None:
    values = np.array([1.0, -2.0, 0.5])
    sigma = np.array([0.1, 0.2, 0.3])
    first = Assay(values, sigma)
    shared = Assay(values, sigma)
    copied = Assay(values.copy(), sigma.copy())
    for assay in (first, shared, copied):
        np.testing.assert_array_equal(assay.values, [1.0, -2.0, 0.5])
        np.testing.assert_array_equal(assay.sigma, [0.1, 0.2, 0.3])
    for other in (shared, copied):
        assert (first == other) is False
        assert (first != other) is True


def test_preference_known_values() -> None:
    row = _base_row()
    assert row.preference == 0.3 / 0.8
    low = replace(row, alpha=0.1, beta=0.1, unfolded=0.8)
    assert math.isnan(low.preference)
    edge = replace(row, alpha=0.1, beta=0.15, unfolded=0.75)
    assert edge.preference == 0.15 / (0.1 + 0.15)
    zero = replace(row, alpha=0.25, beta=0.0, unfolded=0.75)
    assert zero.preference == 0.0


def test_preference_excludes_unfolded_mass() -> None:
    row = _base_row()
    shifted = replace(row, alpha=0.4, beta=0.4, unfolded=0.2)
    assert shifted.preference == 0.5


def test_fold_row_validation() -> None:
    row = _base_row()
    with pytest.raises(ValueError):
        replace(row, sequence="ACD")
    with pytest.raises(ValueError):
        replace(row, sequence="X" * 56)
    with pytest.raises(ValueError):
        replace(row, alpha=1.1, beta=0.0, unfolded=0.0)
    with pytest.raises(ValueError):
        replace(row, alpha=-0.1, beta=0.5, unfolded=0.6)
    with pytest.raises(ValueError):
        replace(row, alpha=0.6)
    with pytest.raises(ValueError):
        replace(row, stability=math.inf)
    with pytest.raises(ValueError):
        replace(row, construct="")
    assert replace(row, alpha=0.52).alpha == 0.52


def test_read_folds_census(frozen: FoldPanel) -> None:
    assert len(frozen.rows) == 60
    assert len(frozen.unique) == 58
    assert len(frozen.controls) == 2
    strata = Counter(u.panel for u in frozen.unique)
    assert strata == {"GA98_L45X": 20, "GB98_T25X": 19, "GB98_T25I_L20X": 19}


def test_bridge_pairs_merge_with_canonical_precedence(frozen: FoldPanel) -> None:
    by_label = {r.label: r for r in frozen.rows}
    first = {u.label: u for u in frozen.unique}["GA98_L45Y"]
    assert first.panel == "GA98_L45X"
    assert first.sequence == by_label["GB98_T25T"].sequence
    assert first.stability == by_label["GB98_T25T"].stability == 3.0
    assert first.construct == first.sequence[0:56]
    second = {u.label: u for u in frozen.unique}["GB98_T25I"]
    assert second.panel == "GB98_T25X"
    assert math.isnan(by_label["GB98_T25I"].stability)
    assert second.stability == by_label["GB98-T25I_L20L"].stability == 5.0
    assert second.construct == second.sequence[0:54]
    labels = {u.label for u in frozen.unique}
    assert "GB98_T25T" not in labels and "GB98-T25I_L20L" not in labels


def test_construct_slices_per_subpanel(frozen: FoldPanel) -> None:
    by_panel = {r.panel: r for r in frozen.rows[::-1]}
    assert by_panel["GA98_L45X"].construct == by_panel["GA98_L45X"].sequence[7:53]
    assert by_panel["GB98_T25X"].construct == by_panel["GB98_T25X"].sequence
    assert by_panel["GB98_T25I_L20X"].construct == by_panel["GB98_T25I_L20X"].sequence[:54]


def test_blank_and_na_stability_are_nan(frozen: FoldPanel) -> None:
    by_label = {r.label: r for r in frozen.rows}
    assert math.isnan(by_label["GB98_T25I"].stability)
    assert math.isnan(by_label["GA98_L45_3"].stability)
    assert by_label["GA98_L45_0"].stability == 1.1


def test_controls_stay_separate(frozen: FoldPanel) -> None:
    assert [c.label for c in frozen.controls] == ["CTRL_A", "CTRL_B"]
    assert all(c.panel == "control" and math.isnan(c.stability) for c in frozen.controls)
    panel_sequences = {r.sequence for r in frozen.rows}
    assert not any(c.sequence in panel_sequences for c in frozen.controls)
    assert frozen.controls[0].preference == 0.3 / 0.8


def test_read_folds_accepts_file_without_byte_order_mark(tmp_path: Path) -> None:
    panel = tmp_path / "panel.csv"
    held = tmp_path / "controls.csv"
    _write(panel, _PANEL_HEADER, _panel_rows(), encoding="utf-8")
    _write(held, _CONTROL_HEADER, _control_rows(), encoding="utf-8")
    assert len(read_folds(panel, held).unique) == 58


def test_fraction_sum_tolerance_boundary(tmp_path: Path) -> None:
    rows = _panel_rows()
    rows[1][3] = "0.12"
    assert len(read_folds(*_pair(tmp_path, rows)).rows) == 60


@pytest.mark.parametrize(
    ("column", "value"),
    [
        (0, "BOGUS"),
        (2, "ACD"),
        (2, "X" * 56),
        (3, "1.5"),
        (3, "-0.1"),
        (3, "0.13"),
        (3, "0.07"),
        (3, "abc"),
        (3, "nan"),
        (3, ""),
        (6, "x"),
        (6, "inf"),
        (7, ""),
    ],
)
def test_read_folds_rejects_malformed_panel_cells(
    tmp_path: Path, column: int, value: str
) -> None:
    rows = _panel_rows()
    rows[1][column] = value
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))


def test_read_folds_rejects_wrong_census(tmp_path: Path) -> None:
    rows = _panel_rows()
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows[:-1]))
    extra = rows + [list(rows[5])]
    extra[-1][1] = "EXTRA"
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, extra))
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, controls=_control_rows()[:1]))


def test_read_folds_rejects_broken_bridges(tmp_path: Path) -> None:
    rows = _panel_rows()
    index = next(i for i, r in enumerate(rows) if r[1] == "GB98_T25T")
    rows[index][2] = rows[index][2][::-1]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))
    rows = _panel_rows()
    rows[index][3:6] = ["0.4", "0.4", "0.2"]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))
    rows = _panel_rows()
    rows[7][2:6] = rows[8][2:6]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))


def test_read_folds_rejects_duplicate_labels(tmp_path: Path) -> None:
    rows = _panel_rows()
    rows[2][1] = rows[1][1]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))
    controls = _control_rows()
    controls[1][0] = controls[0][0]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, controls=controls))


def test_read_folds_rejects_bad_headers_and_ragged_rows(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, header=_PANEL_HEADER[::-1]))
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, control_header=_CONTROL_HEADER[:-1]))
    rows = _panel_rows()
    rows[3] = rows[3][:-1]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))
    panel, held = _pair(tmp_path)
    panel.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_folds(panel, held)


def test_read_folds_rejects_missing_header_field(tmp_path: Path) -> None:
    renamed = [*_PANEL_HEADER[:-1], "record"]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, header=renamed))


def test_read_folds_projects_reordered_and_extra_columns(tmp_path: Path) -> None:
    expected = read_folds(*_pair(tmp_path))
    order = [3, 0, 7, 2, 5, 1, 6, 4]
    header = [*(_PANEL_HEADER[k] for k in order), "megascale_name", "note"]
    rows = [[*(r[k] for k in order), f"x{i}", ""] for i, r in enumerate(_panel_rows())]
    held_header = ["flag", *reversed(_CONTROL_HEADER), "comment"]
    held_rows = [["f", *reversed(r), "c"] for r in _control_rows()]
    got = read_folds(*_pair(tmp_path, rows, held_rows, header, held_header))
    assert got == expected


def test_read_folds_rejects_duplicate_header_names(tmp_path: Path) -> None:
    rows = [[*r, "extra"] for r in _panel_rows()]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows, header=[*_PANEL_HEADER, "V_U"]))
    controls = [[*r, "extra"] for r in _control_rows()]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, controls=controls, control_header=[*_CONTROL_HEADER, "V_U"]))


def test_read_folds_rejects_ragged_rows_with_extra_columns(tmp_path: Path) -> None:
    rows = [[*r, "x"] for r in _panel_rows()]
    rows[4] = rows[4][:-1]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows, header=[*_PANEL_HEADER, "note"]))


def test_read_folds_rejects_wrong_subpanel_census(tmp_path: Path) -> None:
    rows = _panel_rows()
    rows[0][0] = "GB98_T25X"
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))


@pytest.mark.parametrize("subpanel", list(_PREFIX))
def test_read_folds_requires_subpanel_record_prefix(tmp_path: Path, subpanel: str) -> None:
    rows = _panel_rows()
    index = next(i for i, r in enumerate(rows) if r[0] == subpanel and r[6] not in ("", "NA"))
    other = next(p for k, p in _PREFIX.items() if k != subpanel)
    rows[index][7] = other + "7"
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))
    rows[index][7] = "rec7"
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows))


def test_read_folds_allows_any_record_for_missing_stability(tmp_path: Path) -> None:
    rows = _panel_rows()
    rows[1][6:8] = ["NA", "anything"]
    assert len(read_folds(*_pair(tmp_path, rows)).rows) == 60


def test_read_folds_rejects_bad_controls(tmp_path: Path) -> None:
    controls = _control_rows()
    controls[0][1] = controls[0][1][:44] + "A" + controls[0][1][45:]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, controls=controls))
    controls = _control_rows()
    controls[1][1] = controls[0][1]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, controls=controls))
    rows = _panel_rows()
    controls = _control_rows()
    rows[2][2] = controls[0][1]
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, rows, controls))


def test_read_folds_rejects_bad_control_fractions(tmp_path: Path) -> None:
    controls = _control_rows()
    controls[0][2] = "0.9"
    with pytest.raises(ValueError):
        read_folds(*_pair(tmp_path, controls=controls))


def _oracle(a: str, b: str) -> float:
    @functools.cache
    def best(i: int, j: int) -> tuple[int, int]:
        if i == len(a):
            return len(b) - j, 0
        if j == len(b):
            return len(a) - i, 0
        skip_a = best(i + 1, j)
        skip_b = best(i, j + 1)
        both = best(i + 1, j + 1)
        diagonal = (both[0], both[1] - 1) if a[i] == b[j] else (both[0] + 1, both[1])
        return min((skip_a[0] + 1, skip_a[1]), (skip_b[0] + 1, skip_b[1]), diagonal)

    edits, negated = best(0, 0)
    return -negated / (-negated + edits)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("abc", "abc", 1.0),
        ("abc", "abd", 2 / 3),
        ("ab", "ba", 1 / 3),
        ("aaa", "a", 1 / 3),
        ("kitten", "sitting", 4 / 7),
        ("ab", "cd", 0.0),
        ("a", "bab", 1 / 3),
    ],
)
def test_global_identity_known_alignments(a: str, b: str, expected: float) -> None:
    assert global_identity(a, b) == expected
    assert global_identity(b, a) == expected


def test_global_identity_matches_exhaustive_oracle() -> None:
    rng = random.Random(5)
    for _ in range(300):
        a = "".join(rng.choices("ABC", k=rng.randint(1, 9)))
        b = "".join(rng.choices("ABC", k=rng.randint(1, 9)))
        assert global_identity(a, b) == _oracle(a, b)


def test_global_identity_rejects_empty() -> None:
    with pytest.raises(ValueError):
        global_identity("", "a")
    with pytest.raises(ValueError):
        global_identity("a", "")


def _panel() -> list[Reference]:
    refs = [
        Reference("S00000", "A" * 101, ("PF90000",), ("IPR900000",)),
        Reference("S00001", "A" * 20 + "B" * 81, ("PF90001",), ("IPR900001",)),
    ]
    for k in range(2, 25):
        letter = chr(ord("C") + k - 2)
        refs.append(
            Reference(f"S{k:05d}", letter * (101 + k), (f"PF9{k:04d}",), (f"IPR9{k:05d}",))
        )
    return refs


_WT = "A" * 20 + "Z" * 168


def test_validate_references_known_maxima() -> None:
    assert validate_references(_panel(), _WT) == (20 / 101, 20 / 188)


def test_validate_references_rejects_census_and_length() -> None:
    panel = _panel()
    with pytest.raises(ValueError):
        validate_references(panel[:-1], _WT)
    with pytest.raises(ValueError):
        validate_references(panel, _WT[:-1])
    duplicated = panel[:-1] + [replace(panel[-1], accession="S00000")]
    with pytest.raises(ValueError):
        validate_references(duplicated, _WT)
    for length in (100, 506):
        resized = panel[:-1] + [replace(panel[-1], sequence="Y" * length)]
        with pytest.raises(ValueError):
            validate_references(resized, _WT)


@pytest.mark.parametrize(
    ("accession", "pfam", "interpro"),
    [
        ("P01116", ("PF90005",), ("IPR900005",)),
        ("S00005", ("PF00071",), ("IPR900005",)),
        ("S00005", ("PF90005",), ("IPR001806",)),
        ("S00005", ("PF90005",), ("IPR020849",)),
        ("S00005", ("PF90005",), ("IPR003578",)),
        ("S00005", ("PF90005",), ("IPR005225",)),
        ("S00005", ("PF90005",), ("IPR900005", "IPR027417")),
    ],
)
def test_validate_references_rejects_source_family(
    accession: str, pfam: tuple[str, ...], interpro: tuple[str, ...]
) -> None:
    panel = _panel()
    panel[5] = replace(panel[5], accession=accession, pfam=pfam, interpro=interpro)
    with pytest.raises(ValueError):
        validate_references(panel, _WT)


def test_validate_references_rejects_high_identity() -> None:
    panel = _panel()
    panel[3] = replace(panel[3], sequence=panel[2].sequence)
    with pytest.raises(ValueError):
        validate_references(panel, _WT)
    with pytest.raises(ValueError):
        validate_references(_panel(), "A" * 188)


def _items(refs: list[Reference]) -> list[dict[str, object]]:
    return [
        {
            "id": r.accession,
            "accession": r.accession,
            "sequence": r.sequence,
            "pfam": list(r.pfam),
            "interpro": list(r.interpro),
            "length": len(r.sequence),
            "sha256": hashlib.sha256(r.sequence.encode("utf-8")).hexdigest(),
        }
        for r in refs
    ]


def _write_json(path: Path, document: object) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_read_references_round_trip(tmp_path: Path) -> None:
    refs = _panel()
    path = _write_json(tmp_path / "refs.json", {"proteins": _items(refs)})
    assert read_references(path) == tuple(refs)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sha256", "0" * 64),
        ("length", 5),
        ("length", "101"),
        ("length", True),
        ("pfam", [1]),
        ("pfam", "PF90000"),
        ("interpro", None),
        ("sequence", 7),
        ("accession", ""),
    ],
)
def test_read_references_rejects_bad_fields(
    tmp_path: Path, key: str, value: object
) -> None:
    items = _items(_panel())
    items[0][key] = value
    with pytest.raises(ValueError):
        read_references(_write_json(tmp_path / "refs.json", {"proteins": items}))


@pytest.mark.parametrize("key", ["accession", "sequence", "pfam", "interpro", "length", "sha256"])
def test_read_references_rejects_missing_fields(tmp_path: Path, key: str) -> None:
    items = _items(_panel())
    del items[1][key]
    with pytest.raises(ValueError):
        read_references(_write_json(tmp_path / "refs.json", {"proteins": items}))


def test_read_references_rejects_bad_documents(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        read_references(_write_json(tmp_path / "a.json", [1, 2]))
    with pytest.raises(ValueError):
        read_references(_write_json(tmp_path / "b.json", {"proteins": {}}))
    with pytest.raises(ValueError):
        read_references(_write_json(tmp_path / "c.json", {"proteins": [3]}))
    broken = tmp_path / "d.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError):
        read_references(broken)


def test_folds_use_pinned_snapshots(tmp_path: Path) -> None:
    panel, held = _pair(tmp_path)
    pins = {
        "fold_panel": hashlib.sha256(panel.read_bytes()).hexdigest(),
        "fold_controls": hashlib.sha256(held.read_bytes()).hexdigest(),
    }
    inv = Inventory({}, {}, pins)
    expected = read_folds(panel, held)
    panel_snapshot = inv.read_csv("fold_panel", panel)
    held_snapshot = inv.read_csv("fold_controls", held)
    assert read_folds(panel_snapshot, held) == expected
    assert read_folds(panel, held_snapshot) == expected
    assert read_folds(panel_snapshot, held_snapshot) == expected
    panel.write_text("malformed\n", encoding="utf-8")
    held.write_text("malformed\n", encoding="utf-8")
    assert read_folds(panel_snapshot, held_snapshot) == expected
    with pytest.raises(ValueError, match="input digest mismatch"):
        inv.read_csv("fold_panel", panel)
    with pytest.raises(ValueError, match="input digest mismatch"):
        inv.read_csv("fold_controls", held)


def test_folds_require_snapshot_columns(tmp_path: Path) -> None:
    header = [f"{_PANEL_HEADER[0]}_renamed", *_PANEL_HEADER[1:]]
    panel, held = _pair(tmp_path, header=header)
    pins = {
        "fold_panel": hashlib.sha256(panel.read_bytes()).hexdigest(),
        "fold_controls": hashlib.sha256(held.read_bytes()).hexdigest(),
    }
    inv = Inventory({}, {}, pins)
    with pytest.raises(ValueError, match="header"):
        read_folds(inv.read_csv("fold_panel", panel), held)
