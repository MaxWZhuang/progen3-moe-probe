"""Frozen-fixture integrity and independent numerical references."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_FIXTURES = Path(__file__).resolve().parent / "fixtures"
_INDEX_SHA256 = "ecc835db4672e1ab4759b62b2e60a3fb3caa2c08ee01555239454f226204d36c"
_BOUNDARY = 1e-12
_N = 13
_N_LOW = 4
_TOP = 4.0


def _bytes(name: str) -> bytes:
    return (_FIXTURES / name).read_bytes()


def _pair_counts(
    y: NDArray[np.float64], s: NDArray[np.float64]
) -> tuple[int, int, int, int]:
    """Upper-triangle pairs with y differing: comparable, correct, half (score tie), wrong."""
    i, j = np.triu_indices(y.shape[0], 1)
    dy = y[j] - y[i]
    ds = s[j] - s[i]
    comparable = dy != 0
    half = comparable & (ds == 0)
    correct = comparable & (ds != 0) & (np.sign(ds) == np.sign(dy))
    n_comp = int(comparable.sum())
    n_correct = int(correct.sum())
    n_half = int(half.sum())
    return n_comp, n_correct, n_half, n_comp - n_correct - n_half


def _midranks(a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Midrank along the last axis: #{a_j < a_i} + (#{a_j = a_i} + 1) / 2."""
    less = (a[..., None, :] < a[..., :, None]).sum(axis=-1)
    equal = (a[..., None, :] == a[..., :, None]).sum(axis=-1)
    return np.asarray(less + (equal + 1) / 2, dtype=np.float64)


def _labelings() -> NDArray[np.float64]:
    """All distinct arrangements of four distinct lows among nine tied maxima."""
    places = np.array(
        list(itertools.permutations(range(_N), _N_LOW)), dtype=np.int64
    )
    out = np.full((places.shape[0], _N), _TOP, dtype=np.float64)
    out[np.arange(places.shape[0])[:, None], places] = np.arange(
        _N_LOW, dtype=np.float64
    )[None, :]
    return out


def _concordance(
    labels: NDArray[np.float64], s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """W = (correct + half/2) / comparable per row of labels."""
    i, j = np.triu_indices(labels.shape[1], 1)
    dy = labels[:, j] - labels[:, i]
    ds = s[j] - s[i]
    comparable = dy != 0
    half = comparable & (ds == 0)
    correct = comparable & (ds != 0) & (np.sign(ds)[None, :] == np.sign(dy))
    return np.asarray(
        (correct.sum(axis=1) + 0.5 * half.sum(axis=1)) / comparable.sum(axis=1),
        dtype=np.float64,
    )


def _spearman(
    labels: NDArray[np.float64], s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Pearson correlation of midranks of each row of labels with midranks of s."""
    rx = _midranks(s)
    rx = rx - rx.mean()
    ry = _midranks(labels)
    ry = ry - ry.mean(axis=1, keepdims=True)
    num = ry @ rx
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum(axis=1))
    return np.asarray(num / den, dtype=np.float64)


def _split_auroc(
    neg_sets: NDArray[np.int64], s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """AUROC of 'not in neg set' versus 'in neg set' with score ties credited 1/2."""
    n = s.shape[0]
    neg = np.zeros((neg_sets.shape[0], n), dtype=np.float64)
    neg[np.arange(neg_sets.shape[0])[:, None], neg_sets] = 1.0
    pos = 1.0 - neg
    gain = (s[:, None] > s[None, :]) + 0.5 * (s[:, None] == s[None, :])
    u = np.einsum("kp,pn,kn->k", pos, gain.astype(np.float64), neg)
    return np.asarray(u / (pos.sum(axis=1) * neg.sum(axis=1)), dtype=np.float64)


def test_fixture_integrity() -> None:
    """Index and every indexed file match their frozen SHA-256 digests."""
    index_bytes = _bytes("index.json")
    assert hashlib.sha256(index_bytes).hexdigest() == _INDEX_SHA256, "index.json"
    files = json.loads(index_bytes)["files"]
    assert len(files) == 9
    for name, digest in files.items():
        assert hashlib.sha256(_bytes(name)).hexdigest() == digest, name


def test_pair_ties() -> None:
    """Pair counts on the frozen tie case, a hand case, and an all-assay-tie case."""
    case = json.loads(_bytes("numerics.json"))["tie_case"]
    y = np.asarray(case["outcomes"], dtype=np.float64)
    s = np.asarray(case["scores"], dtype=np.float64)
    got = _pair_counts(y, s)
    want = (case["comparable"], case["correct"], case["half"], case["wrong"])
    assert got == want, "tie_case fixture"
    assert got == (5, 3, 1, 1), "tie_case hand count"

    flat = np.full(4, 7.0)
    assert _pair_counts(flat, s) == (0, 0, 0, 0), "all-assay-tie case has no comparable pairs"
    assert _pair_counts(y, np.full(4, 1.0)) == (5, 0, 5, 0), "all-score-tie case is all half"


def test_permutations() -> None:
    """Exact permutation and split inference reproduce all nine frozen cases bitwise."""
    payload = json.loads(_bytes("permutation.json"))
    outcome = np.asarray(payload["outcome"], dtype=np.float64)
    cases = payload["cases"]
    assert len(cases) == 9
    assert len({tuple(c["score"]) for c in cases}) == 9, "cases must be distinct"
    assert int((outcome == _TOP).sum()) == 9

    labels = _labelings()
    assert labels.shape == (17160, _N)
    assert np.unique(labels, axis=0).shape[0] == 17160
    assert int(((labels == outcome).all(axis=1)).sum()) == 1

    neg_sets = np.array(
        list(itertools.combinations(range(_N), _N_LOW)), dtype=np.int64
    )
    assert neg_sets.shape[0] == 715
    obs_neg = np.flatnonzero(outcome != _TOP)[None, :]

    for k, case in enumerate(cases):
        s = np.asarray(case["score"], dtype=np.float64)
        want = case["expected"]
        label = f"case {k} {case['arm']} {case['direction']}"

        n_comp, n_correct, n_half, _ = _pair_counts(outcome, s)
        assert n_comp == want["comparable_pairs"] == 42, label
        w_obs = (n_correct + 0.5 * n_half) / n_comp
        assert w_obs == want["W"], label
        w_all = _concordance(labels, s)
        w_extreme = np.abs(w_all - 0.5) >= abs(w_obs - 0.5) - _BOUNDARY
        assert np.count_nonzero(w_extreme) / 17160 == want["W_p_two_sided"], label

        rho_obs = _spearman(outcome[None, :], s)[0]
        assert rho_obs == want["rho"], label
        rho_all = _spearman(labels, s)
        rho_extreme = np.abs(rho_all) >= abs(rho_obs) - _BOUNDARY
        assert np.count_nonzero(rho_extreme) / 17160 == want["rho_p_two_sided"], label

        auroc_obs = _split_auroc(obs_neg, s)[0]
        assert auroc_obs == want["auroc"], label
        assert auroc_obs * 36 == want["mann_whitney_u"], label
        auroc_all = _split_auroc(neg_sets, s)
        auroc_extreme = np.abs(auroc_all - 0.5) >= abs(auroc_obs - 0.5) - _BOUNDARY
        assert np.count_nonzero(auroc_extreme) / 715 == want["auroc_p_two_sided"], label

        assert want["n"] == _N, label
        assert want["n_distinct_labelings"] == 17160, label
        assert want["expected_distinct_labelings"] == 17160, label
        assert (want["n_pos"], want["n_neg"], want["n_splits"]) == (9, 4, 715), label


def test_utility_totals() -> None:
    """Pooled transition table from site rows matches the frozen totals."""
    rows = np.asarray(json.loads(_bytes("sites.json"))["rows"], dtype=object)
    assert rows.shape[0] == 167
    table = rows[:, 2:11].astype(np.int64).sum(axis=0).reshape(3, 3)
    assert table.tolist() == [[8989, 0, 548], [0, 0, 0], [575, 0, 15294]]
    assert int(table[0, 2]) == 548
    assert int(table[2, 0]) == 575
    assert int(table.sum()) == 25406

    frozen = json.loads(_bytes("utility.json"))
    assert frozen["site_count"] == 167
    assert frozen["table"] == table.tolist()
    assert (frozen["fixed"], frozen["broken"], frozen["comparable"]) == (548, 575, 25406)
    assert frozen["summaries"]["pooled"]["estimate"] == (548 - 575) / 25406
