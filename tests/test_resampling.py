"""Closed-form and brute-force oracles for site-block resampling statistics."""

import json
import math
import random
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_FIXTURES = Path(__file__).resolve().parent / "fixtures"
_SEED = 20260414
_MIN_VARIANTS = 10.0
_MIN_SNR_PAIRS = 10
_CLOSURE = 1e-12
_COLUMNS = (
    "position",
    "n",
    "c00",
    "c01",
    "c02",
    "c10",
    "c11",
    "c12",
    "c20",
    "c21",
    "c22",
    "utility",
    "pairs_snr",
    "twice_credit_delta_snr",
    "utility_snr",
)
_ORDERED_SERIES = ("utility", "utility_5000", "pooled")
_SNR_SERIES = ("equal_site_defined", "pair_weighted", "filtered_ge_min_pairs")
_CREDIT = np.array([0.0, 0.5, 1.0], dtype=np.float64)
_TWICE_CREDIT = np.array([0, 1, 2], dtype=np.int64)


_QUANTILE_ESTIMATE = {
    "AbundancePCA": 0.0166897097004729,
    "MoCHI -ddG_f": 0.007964329419999971,
    "RAF1 BindingPCA": 0.00368550385918677,
}
_QUANTILE_ULP = {"AbundancePCA": 0, "MoCHI -ddG_f": 16, "RAF1 BindingPCA": 20}


def _ordinal(x: float) -> int:
    """Monotone integer index of a finite float64 on the ULP grid."""
    bits = int(struct.unpack("<q", struct.pack("<d", x))[0])
    return bits if bits >= 0 else -(bits & 0x7FFFFFFFFFFFFFFF)


@dataclass(frozen=True, slots=True)
class _Stats:
    """Bootstrap summary of one replicate series."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    n_boot: int
    n_valid_draws: int
    n_degenerate_draws: int
    n_units: int

    def __post_init__(self) -> None:
        if self.n_valid_draws + self.n_degenerate_draws != self.n_boot:
            raise ValueError("valid and degenerate draws must add up to n_boot")


@dataclass(frozen=True, slots=True)
class _Take:
    """Mass drawn from each variant, listed in rank order, out of a total `mass`."""

    order: NDArray[np.intp]
    mass: float
    taken: NDArray[np.float64]


def _json(name: str) -> object:
    return json.loads((_FIXTURES / name).read_text(encoding="utf-8"))


def _get(node: object, *path: str) -> object:
    for key in path:
        assert isinstance(node, dict), f"expected an object before key {key!r}"
        node = node[key]
    return node


def _keys(node: object) -> tuple[str, ...]:
    assert isinstance(node, dict), "expected an object"
    return tuple(str(key) for key in node)


def _as_list(node: object) -> list[object]:
    assert isinstance(node, list), "expected an array"
    return node


def _as_int(node: object) -> int:
    assert isinstance(node, int) and not isinstance(node, bool), f"expected an integer, got {node!r}"
    return node


def _as_float(node: object) -> float:
    assert isinstance(node, (int, float)) and not isinstance(node, bool), f"expected a number, got {node!r}"
    return float(node)


def _as_strs(node: object) -> tuple[str, ...]:
    items = _as_list(node)
    assert all(isinstance(item, str) for item in items), "expected strings"
    return tuple(str(item) for item in items)


def _ints(node: object) -> NDArray[np.int64]:
    return np.array(_as_list(node), dtype=np.int64)


def _floats(node: object) -> NDArray[np.float64]:
    return np.array(_as_list(node), dtype=np.float64)


def _stats(node: object) -> _Stats:
    return _Stats(
        estimate=_as_float(_get(node, "estimate")),
        se=_as_float(_get(node, "se")),
        ci_low=_as_float(_get(node, "ci_low")),
        ci_high=_as_float(_get(node, "ci_high")),
        n_boot=_as_int(_get(node, "n_boot")),
        n_valid_draws=_as_int(_get(node, "n_valid_draws")),
        n_degenerate_draws=_as_int(_get(node, "n_degenerate_draws")),
        n_units=_as_int(_get(node, "n_units")),
    )


def _bits(x: float) -> int:
    return int(struct.unpack("<Q", struct.pack("<d", x))[0])


def _same(a: float, b: float) -> bool:
    return _bits(a) == _bits(b)


def _assert_bits(name: str, got: NDArray[np.float64], want: NDArray[np.float64]) -> None:
    got = np.ascontiguousarray(got, dtype=np.float64)
    want = np.ascontiguousarray(want, dtype=np.float64)
    assert got.shape == want.shape, f"{name}: replay shape {got.shape} != stored shape {want.shape}"
    bad = np.flatnonzero(got.view(np.uint64) != want.view(np.uint64))
    assert bad.size == 0, (
        f"{name}: {bad.size} of {got.size} entries differ bitwise; first at index {int(bad[0])}: "
        f"replay {float(got[bad[0]])!r} ({float(got[bad[0]]).hex()}), "
        f"stored {float(want[bad[0]])!r} ({float(want[bad[0]]).hex()})"
    )


def _integers(column: NDArray[np.float64], label: str) -> NDArray[np.int64]:
    values = column.astype(np.int64)
    assert np.array_equal(values.astype(np.float64), column), f"{label}: column holds non-integer entries"
    return values


def _draws(n: int, k: int, seed: int) -> NDArray[np.uint16]:
    """Row-major stream of `n * k` values `randrange(k)` from a Mersenne generator seeded by `seed`."""
    rng = random.Random(seed)
    flat = np.fromiter((rng.randrange(k) for _ in range(n * k)), dtype=np.uint16, count=n * k)
    return flat.reshape(n, k)


def _fixture_draws(name: str) -> NDArray[np.uint16]:
    draws = np.load(_FIXTURES / name, allow_pickle=False)
    assert isinstance(draws, np.ndarray)
    assert draws.dtype == np.dtype("<u2"), f"{name}: dtype {draws.dtype}, expected little-endian uint16"
    return draws


def _replicate_keys() -> tuple[str, ...]:
    with np.load(_FIXTURES / "replicates.npz", allow_pickle=False) as archive:
        return tuple(archive.files)


def _replicate(key: str) -> NDArray[np.float64]:
    with np.load(_FIXTURES / "replicates.npz", allow_pickle=False) as archive:
        series = archive[key]
    assert isinstance(series, np.ndarray)
    assert series.dtype == np.dtype("<f8"), f"{key}: dtype {series.dtype}, expected little-endian float64"
    return series


def _raw_rows() -> NDArray[np.float64]:
    doc = _json("sites.json")
    assert _as_strs(_get(doc, "columns")) == _COLUMNS, "site columns differ from the declared layout"
    rows = _floats(_get(doc, "rows"))
    rows.setflags(write=False)
    return rows


def _eligible_sites(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """Rows with K >= 10 variants, ordered by ascending position; undefined entries stay NaN."""
    kept = rows[rows[:, 1] >= _MIN_VARIANTS]
    return kept[np.argsort(kept[:, 0], kind="stable")]


def _table(sites: NDArray[np.float64]) -> NDArray[np.int64]:
    return sites[:, 2:11].astype(np.int64).reshape(-1, 3, 3)


def _utility(table: NDArray[np.int64]) -> NDArray[np.float64]:
    """Per-site U = W_D - W_C, each W the credit-weighted marginal mean of the C-to-D table."""
    pairs = table.sum(axis=(1, 2)).astype(np.float64)
    w_d = (table.sum(axis=1) @ _CREDIT) / pairs
    w_c = (table.sum(axis=2) @ _CREDIT) / pairs
    return np.asarray(w_d - w_c, dtype=np.float64)


def _twice_net(table: NDArray[np.int64]) -> NDArray[np.int64]:
    """Integer 2 (credit_D - credit_C) summed over the pairs of each site."""
    return np.asarray((table.sum(axis=1) - table.sum(axis=2)) @ _TWICE_CREDIT, dtype=np.int64)


def _half_ratio(twice: NDArray[np.int64], pairs: NDArray[np.int64]) -> NDArray[np.float64]:
    """Elementwise (twice / 2) / pairs, NaN where pairs == 0."""
    out = np.full(pairs.shape, np.nan)
    np.divide(0.5 * twice, pairs, out=out, where=pairs > 0)
    return out


def _counts(draws: NDArray[np.uint16], s: int) -> NDArray[np.int64]:
    """Site multiplicities of each replicate, shape (replicates, sites)."""
    r = draws.shape[0]
    flat = (np.arange(r, dtype=np.int64)[:, None] * s + draws.astype(np.int64)).ravel()
    return np.bincount(flat, minlength=r * s).reshape(r, s).astype(np.int64)


def _identity(s: int) -> NDArray[np.uint16]:
    return np.arange(s, dtype=np.uint16)[None, :]


def _ordered_mean(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row means: left-to-right sum with zero fillers over the finite count; NaN for rows without finite entries."""
    finite = np.isfinite(x)
    total = np.add.accumulate(np.where(finite, x, 0.0), axis=1)[:, -1]
    count = finite.sum(axis=1)
    out = np.full(total.shape, np.nan)
    np.divide(total, count, out=out, where=count > 0)
    return out


def _pooled(draws: NDArray[np.uint16], twice: NDArray[np.int64], pairs: NDArray[np.int64]) -> NDArray[np.float64]:
    """Replicate ratio of integer totals, (sum twice / 2) / (sum pairs)."""
    counts = _counts(draws, twice.size)
    return _half_ratio(counts @ twice, counts @ pairs)


def _snr_series(
    pairs: NDArray[np.int64], twice: NDArray[np.int64], draws: NDArray[np.uint16]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Equal-site defined, pair-weighted and min-pairs filtered replicates, sharing one set of draws."""
    u = _half_ratio(twice, pairs)
    filtered = np.where(pairs >= _MIN_SNR_PAIRS, u, np.nan)
    return _ordered_mean(u[draws]), _pooled(draws, twice, pairs), _ordered_mean(filtered[draws])


def _quantile(valid: NDArray[np.float64], q: float) -> float:
    """Type-7 quantile v[lo] + (v[hi] - v[lo]) (pos - lo), pos = (n - 1) q, of sorted values; NaN if empty."""
    if valid.size == 0:
        return math.nan
    pos = (valid.size - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return float(valid[lo] + (valid[hi] - valid[lo]) * (pos - lo))


def _summarize(estimate: float, draws: NDArray[np.float64], n_units: int) -> _Stats:
    """Ordered SE over sorted finite draws, sqrt(sum (v - mean)^2 / (n - 1)); NaN if fewer than two."""
    valid = np.sort(draws[~np.isnan(draws)])
    n = int(valid.size)
    if n >= 2:
        mean = np.add.accumulate(valid)[-1] / n
        squares = np.square(valid - mean)
        se = math.sqrt(float(np.add.accumulate(squares)[-1]) / (n - 1))
    else:
        se = math.nan
    return _Stats(
        estimate=estimate,
        se=se,
        ci_low=_quantile(valid, 0.025),
        ci_high=_quantile(valid, 0.975),
        n_boot=int(draws.size),
        n_valid_draws=n,
        n_degenerate_draws=int(draws.size) - n,
        n_units=n_units,
    )


def _check_stats(name: str, got: _Stats, want: _Stats) -> None:
    floats = (
        ("estimate", got.estimate, want.estimate),
        ("se", got.se, want.se),
        ("ci_low", got.ci_low, want.ci_low),
        ("ci_high", got.ci_high, want.ci_high),
    )
    for label, a, b in floats:
        assert _same(a, b), f"{name}.{label}: replay {a!r} ({a.hex()}) != stored {b!r} ({b.hex()})"
    counts = (
        ("n_boot", got.n_boot, want.n_boot),
        ("n_valid_draws", got.n_valid_draws, want.n_valid_draws),
        ("n_degenerate_draws", got.n_degenerate_draws, want.n_degenerate_draws),
        ("n_units", got.n_units, want.n_units),
    )
    for label, a, b in counts:
        assert a == b, f"{name}.{label}: replay {a} != stored {b}"


def _check_series(name: str, got: NDArray[np.float64], estimate: float, want: _Stats, n_units: int) -> None:
    _assert_bits(f"replicates[{name}]", got, _replicate(name))
    _check_stats(name, _summarize(estimate, got, n_units), want)


def _midranks(v: NDArray[np.float64], m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Weighted midranks (weight below) + (weight tied + 1) / 2 of values `v` under weights `m` of shape (R, S)."""
    below = m @ (v[:, None] < v[None, :]).astype(np.float64)
    tied = m @ (v[:, None] == v[None, :]).astype(np.float64)
    return np.asarray(below + 0.5 * (tied + 1.0), dtype=np.float64)


def _weighted_rho(x: NDArray[np.float64], y: NDArray[np.float64], m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Weighted Pearson correlation of midranks about (n + 1) / 2; NaN if n < 2 or a rank variance vanishes."""
    n = m.sum(axis=1)
    centre = (0.5 * (n + 1.0))[:, None]
    da = _midranks(x, m) - centre
    db = _midranks(y, m) - centre
    sab = np.add.accumulate(m * da * db, axis=1)[:, -1]
    saa = np.add.accumulate(m * da * da, axis=1)[:, -1]
    sbb = np.add.accumulate(m * db * db, axis=1)[:, -1]
    ok = (n >= 2.0) & (saa > 0.0) & (sbb > 0.0)
    out = np.full(n.shape, np.nan)
    out[ok] = sab[ok] / np.sqrt(saa[ok] * sbb[ok])
    return out


def _literal_midranks(v: NDArray[np.float64]) -> NDArray[np.float64]:
    less = (v[None, :] < v[:, None]).sum(axis=1)
    equal = (v[None, :] == v[:, None]).sum(axis=1)
    return np.asarray(less + 0.5 * (equal + 1.0), dtype=np.float64)


def _rank_order(score: NDArray[np.float64], ids: NDArray[np.str_], descending: bool) -> NDArray[np.intp]:
    """Permutation sorting by score (descending or ascending), ties broken by ascending id."""
    id_rank = np.unique(ids, return_inverse=True)[1].reshape(-1)
    return np.lexsort((id_rank, -score if descending else score))


def _dedup_pick(
    score: NDArray[np.float64],
    ids: NDArray[np.str_],
    sites: NDArray[np.int64],
    mult: NDArray[np.int64],
    k: int,
) -> NDArray[np.intp] | None:
    """Top-k rows over distinct ids of drawn sites, each id once; None when fewer than k distinct ids."""
    order = _rank_order(score, ids, descending=True)
    drawn = order[mult[sites[order]] > 0]
    first = np.unique(ids[drawn], return_index=True)[1]
    kept = drawn[np.sort(first)]
    return None if kept.size < k else kept[:k]


def _weighted_take(
    score: NDArray[np.float64],
    ids: NDArray[np.str_],
    sites: NDArray[np.int64],
    mult: NDArray[np.int64],
    k: int,
) -> _Take | None:
    """Top mass W k / N under site-multiplicity weights with fractional boundary; None if W = 0 or k > N."""
    weight = mult[sites].astype(np.float64)
    total = float(weight.sum())
    if total == 0.0 or k > ids.size:
        return None
    mass = total * k / ids.size
    order = _rank_order(score, ids, descending=True)
    ws = weight[order]
    before = np.add.accumulate(ws) - ws
    return _Take(order=order, mass=mass, taken=np.clip(mass - before, 0.0, ws))


def _weighted_mean(take: _Take, y: NDArray[np.float64]) -> float:
    return float(np.add.accumulate(take.taken * y[take.order])[-1] / take.mass)


def test_draws() -> None:
    for name, n, k in (("draws_167.npy", 5000, 167), ("draws_183.npy", 1000, 183)):
        expected = _draws(n, k, _SEED)
        stored = _fixture_draws(name)
        assert stored.shape == (n, k), f"{name}: shape {stored.shape}, expected {(n, k)}"
        assert stored.flags.c_contiguous, f"{name}: stored array is not row-major"
        assert int(stored.max()) < k, f"{name}: draw value {int(stored.max())} is not below k={k}"
        bad = np.argwhere(stored != expected)
        assert bad.shape[0] == 0, (
            f"{name}: {bad.shape[0]} of {n * k} entries differ from the seeded stream; first at draw "
            f"{int(bad[0, 0])}, position {int(bad[0, 1])}: stored {int(stored[bad[0, 0], bad[0, 1]])}, "
            f"expected {int(expected[bad[0, 0], bad[0, 1]])}"
        )
        raw = (_FIXTURES / name).read_bytes()
        assert raw[:6] == b"\x93NUMPY", f"{name}: missing array magic"
        assert raw[-expected.nbytes :] == expected.tobytes(), f"{name}: payload bytes differ from the seeded stream"
        row_totals = _counts(stored, k).sum(axis=1)
        assert np.all(row_totals == k), f"{name}: a draw does not contain exactly {k} site picks"

    long = _fixture_draws("draws_167.npy")
    prefix = _draws(1000, 167, _SEED)
    assert np.array_equal(long[:1000], prefix), "draws_167: first 1000 draws are not the 1000-draw stream"
    assert long[:1000].tobytes() == prefix.tobytes(), "draws_167: first 1000 draws differ in bytes"


def test_site_population() -> None:
    doc = _json("utility.json")
    assert _as_int(_get(doc, "seed")) == _SEED, "utility.json seed differs from the draw seed"

    sample = np.zeros((3, 15))
    sample[:, 0] = (30.0, 10.0, 20.0)
    sample[:, 1] = (12.0, 9.0, 10.0)
    sample[2, 14] = np.nan
    kept = _eligible_sites(sample)
    assert kept[:, 0].tolist() == [20.0, 30.0], f"eligible positions {kept[:, 0].tolist()}, expected [20.0, 30.0]"
    assert kept[:, 1].tolist() == [10.0, 12.0], f"eligible sizes {kept[:, 1].tolist()}, expected [10.0, 12.0]"
    assert np.isnan(kept[0, 14]) and kept[1, 14] == 0.0, "undefined entry was dropped or coerced"
    assert sample[:, 0].tolist() == [30.0, 10.0, 20.0], "eligibility selection mutated its input"

    raw = _raw_rows()
    assert raw.shape == (167, 15), f"site rows: shape {raw.shape}, expected (167, 15)"
    sites = _eligible_sites(raw)
    s = sites.shape[0]
    assert s == _as_int(_get(doc, "site_count")) == 167, f"eligible site count {s}, expected 167"
    assert float(sites[:, 1].min()) >= _MIN_VARIANTS, "an eligible site has fewer than 10 variants"
    assert np.array_equal(np.sort(raw[:, 0]), sites[:, 0]), "eligible rows are not a permutation of the stored rows"
    position = _integers(sites[:, 0], "position")
    assert np.all(np.diff(position) > 0), "positions are not strictly increasing"

    table = _table(sites)
    assert np.array_equal(table.reshape(s, 9).astype(np.float64), sites[:, 2:11]), "table cells are not integers"
    n = _integers(sites[:, 1], "n")
    pairs = table.sum(axis=(1, 2))
    assert int(pairs.min()) > 0, f"site {int(position[np.argmin(pairs)])} has no comparable pair"
    assert np.all(pairs <= n * (n - 1) // 2), "a site has more comparable pairs than variant pairs"

    total = table.sum(axis=0)
    stored_total = _ints(_get(doc, "table"))
    assert np.array_equal(total, stored_total), f"pooled table {total.tolist()} != stored {stored_total.tolist()}"
    fixed, broken = _as_int(_get(doc, "fixed")), _as_int(_get(doc, "broken"))
    comparable = _as_int(_get(doc, "comparable"))
    assert int(total[0, 2]) == fixed, f"fixed count {int(total[0, 2])}, stored {fixed}"
    assert int(total[2, 0]) == broken, f"broken count {int(total[2, 0])}, stored {broken}"
    assert int(total.sum()) == comparable, f"comparable pairs {int(total.sum())}, stored {comparable}"
    assert not total[1].any() and not total[:, 1].any(), "pooled table has mass in the half-credit class"
    assert int(total[0, 0] + total[2, 2]) + fixed + broken == comparable, "fixed + broken + unchanged != comparable"

    u = _utility(table)
    _assert_bits("site utility W_D - W_C", u, sites[:, 11])
    transition = (
        (table[:, 0, 2] - table[:, 2, 0]) + 0.5 * (table[:, 0, 1] + table[:, 1, 2] - table[:, 1, 0] - table[:, 2, 1])
    ) / pairs
    gap = np.abs(u - transition)
    assert float(gap.max()) <= _CLOSURE, (
        f"transition identity fails at site {int(position[np.argmax(gap)])}: |gap| {float(gap.max())!r}"
    )

    snr_pairs = _integers(sites[:, 12], "pairs_snr")
    twice = _integers(sites[:, 13], "twice_credit_delta_snr")
    assert np.all(snr_pairs >= 0) and np.all(snr_pairs <= pairs), "SNR pairs fall outside [0, comparable pairs]"
    assert np.all(np.abs(twice) <= 2 * snr_pairs), "twice net credit exceeds twice the SNR pair count"
    u_snr = _half_ratio(twice, snr_pairs)
    stored_snr = sites[:, 14]
    undefined = snr_pairs == 0
    assert np.array_equal(np.isnan(stored_snr), undefined), "stored SNR utility is undefined at the wrong sites"
    assert np.array_equal(np.isnan(u_snr), undefined), "replayed SNR utility is undefined at the wrong sites"
    _assert_bits("site SNR utility", u_snr[~undefined], stored_snr[~undefined])
    stored_undefined = _ints(_get(doc, "undefined")).tolist()
    assert position[undefined].tolist() == stored_undefined == [172], (
        f"undefined sites {position[undefined].tolist()}, stored {stored_undefined}"
    )
    assert 172 in position.tolist(), "site 172 was dropped before indexing"

    got_counts = (int((~undefined).sum()), int(snr_pairs.sum()), int((snr_pairs >= _MIN_SNR_PAIRS).sum()))
    want_counts = tuple(_ints(_get(doc, "snr_counts")).tolist())
    assert got_counts == want_counts, f"SNR counts (defined, pairs, >=10 pairs) {got_counts}, stored {want_counts}"


def test_ordered_means() -> None:
    cancel = np.array([[1e16, 1.0, -1e16]])
    got = _ordered_mean(cancel)
    assert got.shape == (1,) and got[0] == 0.0, f"ordered mean of [1e16, 1, -1e16] is {got.tolist()}, expected [0.0]"

    holes = np.array([[2.0, np.nan, 4.0], [np.nan, np.nan, np.nan], [np.nan, 5.0, 7.0]])
    before = holes.copy()
    means = _ordered_mean(holes)
    assert np.array_equal(holes, before, equal_nan=True), "ordered mean mutated its input"
    assert means[0] == 3.0 and means[2] == 6.0, f"finite-count means {means.tolist()}, expected 3.0 and 6.0"
    assert math.isnan(means[1]), f"row without finite entries gave {means[1]!r}, expected NaN"

    hand = _summarize(0.0, np.array([math.nan, 1.0, 3.0, math.nan]), 4)
    assert (hand.n_boot, hand.n_valid_draws, hand.n_degenerate_draws) == (4, 2, 2), f"draw counts {hand}"
    assert hand.se == math.sqrt(2.0), f"SE of [1, 3] is {hand.se!r}, expected sqrt(2)"
    assert abs(hand.ci_low - 1.05) <= _CLOSURE and abs(hand.ci_high - 2.95) <= _CLOSURE, f"type-7 bounds {hand}"
    five = _summarize(3.0, np.array([5.0, 3.0, 1.0, 4.0, 2.0]), 5)
    assert abs(five.se - math.sqrt(2.5)) <= _CLOSURE, f"SE of 1..5 is {five.se!r}, expected sqrt(2.5)"
    assert abs(five.ci_low - 1.1) <= _CLOSURE and abs(five.ci_high - 4.9) <= _CLOSURE, f"type-7 bounds {five}"
    single = _summarize(0.0, np.array([math.nan, 5.0]), 2)
    assert math.isnan(single.se), f"SE from one finite draw is {single.se!r}; undefined: fewer than two finite draws"
    assert single.ci_low == 5.0 and single.ci_high == 5.0, f"single-draw bounds {single}"
    empty = _summarize(0.0, np.array([math.nan, math.nan]), 2)
    undefined = (empty.se, empty.ci_low, empty.ci_high)
    assert all(math.isnan(v) for v in undefined), f"no finite draw: {undefined}, expected all NaN"
    assert empty.n_valid_draws == 0 and empty.n_degenerate_draws == 2, f"empty draw counts {empty}"

    doc = _json("utility.json")
    assert sorted(_replicate_keys()) == sorted(_keys(_get(doc, "summaries"))) == sorted(
        _ORDERED_SERIES + _SNR_SERIES
    ), f"replicate keys {sorted(_replicate_keys())} differ from the summary keys"

    sites = _eligible_sites(_raw_rows())
    s = sites.shape[0]
    table = _table(sites)
    pairs = table.sum(axis=(1, 2))
    assert int(pairs.min()) > 0, "a site without comparable pairs has undefined U"
    u = _utility(table)
    twice = _twice_net(table)
    long = _fixture_draws("draws_167.npy")
    short = long[:1000]

    point = float(_ordered_mean(u[None, :])[0])
    assert abs(point - math.fsum(u.tolist()) / s) <= _CLOSURE, f"site-equal point estimate {point!r} off the exact mean"
    summaries = _get(doc, "summaries")
    _check_series("utility", _ordered_mean(u[short]), point, _stats(_get(summaries, "utility")), s)
    _check_series("utility_5000", _ordered_mean(u[long]), point, _stats(_get(summaries, "utility_5000")), s)

    pooled_point = float(_pooled(_identity(s), twice, pairs)[0])
    fixed, broken = _as_int(_get(doc, "fixed")), _as_int(_get(doc, "broken"))
    closed_form = (fixed - broken) / _as_int(_get(doc, "comparable"))
    assert _same(pooled_point, closed_form), f"pooled point estimate {pooled_point!r} != (fixed - broken) / pairs {closed_form!r}"
    _check_series("pooled", _pooled(short, twice, pairs), pooled_point, _stats(_get(summaries, "pooled")), s)


def test_snr_estimators() -> None:
    hand_pairs = np.array([4, 0, 12], dtype=np.int64)
    hand_twice = np.array([2, 0, -6], dtype=np.int64)
    hand_draws = np.array([[0, 1, 2], [1, 1, 1], [0, 0, 0]], dtype=np.uint16)
    equal, pooled, filtered = _snr_series(hand_pairs, hand_twice, hand_draws)
    assert equal[0] == 0.0, f"equal-site mean over defined sites {equal[0]!r}, expected 0.0"
    assert pooled[0] == -0.125, f"pair-weighted estimate {pooled[0]!r}, expected -0.125"
    assert filtered[0] == -0.25, f"min-pairs filtered mean {filtered[0]!r}, expected -0.25"
    assert np.all(np.isnan([equal[1], pooled[1], filtered[1]])), "a draw of undefined sites gave a defined estimate"
    assert equal[2] == 0.25 and pooled[2] == 0.25, f"repeated defined site: {equal[2]!r}, {pooled[2]!r}, expected 0.25"
    assert math.isnan(filtered[2]), f"no site reaches 10 pairs but the filtered mean is {filtered[2]!r}"

    doc = _json("utility.json")
    sites = _eligible_sites(_raw_rows())
    s = sites.shape[0]
    pairs = _integers(sites[:, 12], "pairs_snr")
    twice = _integers(sites[:, 13], "twice_credit_delta_snr")
    short = _fixture_draws("draws_167.npy")[:1000]

    series = _snr_series(pairs, twice, short)
    point = _snr_series(pairs, twice, _identity(s))
    summaries = _get(doc, "summaries")
    for name, replicates, estimate in zip(_SNR_SERIES, series, point, strict=True):
        _check_series(name, replicates, float(estimate[0]), _stats(_get(summaries, name)), s)

    u = _half_ratio(twice, pairs)
    defined = pairs >= 1
    eligible = pairs >= _MIN_SNR_PAIRS
    equal_closed = math.fsum(u[defined].tolist()) / int(defined.sum())
    filtered_closed = math.fsum(u[eligible].tolist()) / int(eligible.sum())
    pooled_closed = 0.5 * int(twice.sum()) / int(pairs.sum())
    assert abs(float(point[0][0]) - equal_closed) <= _CLOSURE, f"equal-site point {float(point[0][0])!r} off {equal_closed!r}"
    assert abs(float(point[2][0]) - filtered_closed) <= _CLOSURE, f"filtered point {float(point[2][0])!r} off {filtered_closed!r}"
    assert _same(float(point[1][0]), pooled_closed), f"pair-weighted point {float(point[1][0])!r} != {pooled_closed!r}"

    stored = _replicate("equal_site_defined")
    assert stored.size == 1000 and int(np.isnan(stored).sum()) == 0, "stored SNR replicates contain degenerate draws"
    only_undefined = np.full((1, s), int(np.flatnonzero(~defined)[0]), dtype=np.uint16)
    degenerate = _snr_series(pairs, twice, only_undefined)
    values = [float(v[0]) for v in degenerate]
    assert all(math.isnan(v) for v in values), f"draw of the undefined site gave {values}, expected all NaN"


def test_shortlist() -> None:
    doc = _json("selection.json")
    k_hist = _as_int(_get(doc, "k"))
    sites_total = _as_int(_get(doc, "sites"))
    assert k_hist == 50, f"historical shortlist size {k_hist}, expected 50"
    turnover = _as_int(_get(doc, "turnover"))
    jaccard = _as_float(_get(doc, "jaccard"))
    assert 0 <= turnover <= k_hist, f"turnover {turnover} outside [0, {k_hist}]"
    assert _same(jaccard, (k_hist - turnover) / (k_hist + turnover)), (
        f"jaccard {jaccard!r} != (k - turnover) / (k + turnover) = {(k_hist - turnover) / (k_hist + turnover)!r}"
    )
    draws = _fixture_draws("draws_183.npy")
    assert draws.shape == (1000, sites_total), f"draws_183 shape {draws.shape}, expected (1000, {sites_total})"

    assays = _get(doc, "assays")
    names = _keys(assays)
    assert len(names) == 3, f"assay count {len(names)}, expected 3"
    for name in names:
        arm, ref = _as_float(_get(assays, name, "mean_y_arm")), _as_float(_get(assays, name, "mean_y_ref"))
        delta = _as_float(_get(assays, name, "delta_mean_y"))
        assert _same(arm - ref, delta), f"{name}: delta {delta!r} != arm - ref {arm - ref!r}"
        assert _same(_as_float(_get(assays, name, "delta_V_k")), delta), f"{name}: delta_V_k differs from delta_mean_y"
        dedup = _stats(_get(assays, name, "bootstrap_site_dedup", "delta_mean_y"))
        quantile = _stats(_get(assays, name, "bootstrap_quantile_mean", "delta_mean_y"))
        assert _same(dedup.estimate, delta), f"{name}: site-deduplicated estimate {dedup.estimate!r} != {delta!r}"
        assert _same(quantile.estimate, _QUANTILE_ESTIMATE[name]), f"{name}: quantile-mean estimate {quantile.estimate!r} != {_QUANTILE_ESTIMATE[name]!r}"
        gap = abs(_ordinal(quantile.estimate) - _ordinal(delta))
        assert gap == _QUANTILE_ULP[name], f"{name}: quantile-mean estimate is {gap} ULP from delta, expected {_QUANTILE_ULP[name]}"
        for label, stats in (("site_dedup", dedup), ("quantile_mean", quantile)):
            assert stats.n_boot == draws.shape[0], f"{name}.{label}: n_boot {stats.n_boot}, expected {draws.shape[0]}"
            assert stats.n_units == sites_total, f"{name}.{label}: n_units {stats.n_units}, expected {sites_total}"
            assert stats.se > 0.0 and stats.ci_low <= stats.ci_high, f"{name}.{label}: invalid uncertainty {stats}"
        assert dedup.se != quantile.se, f"{name}: the two estimands report the same SE {dedup.se!r}"
        assert (dedup.ci_low, dedup.ci_high) != (quantile.ci_low, quantile.ci_high), f"{name}: the estimands share one interval"

    syn = _get(doc, "synthetic")
    ids = np.array(_as_strs(_get(syn, "ids")))
    score = _floats(_get(syn, "score"))
    outcome = _floats(_get(syn, "outcome"))
    site = _ints(_get(syn, "sites"))
    mult = _ints(_get(syn, "multiplicity"))
    k = _as_int(_get(syn, "k"))
    assert int(mult.sum()) == mult.size, "a draw of S sites must have multiplicities summing to S"

    top = _rank_order(score, ids, descending=True)
    assert ids[top].tolist() == ["a", "b", "c", "d"], f"top order {ids[top].tolist()}, expected score then id"
    assert score[top][k - 1] == score[top][k], "boundary tie between ranks k and k+1 was not preserved"
    bottom = _rank_order(score, ids, descending=False)
    assert ids[bottom].tolist() == ["d", "a", "b", "c"], f"bottom order {ids[bottom].tolist()}, expected d, a, b, c"

    pick = _dedup_pick(score, ids, site, mult, k)
    assert pick is not None, "site-deduplicated list is undefined for multiplicities [2, 1, 0]"
    assert ids[pick].tolist() == list(_as_strs(_get(syn, "dedup_ids"))) == ["a", "c"], f"dedup ids {ids[pick].tolist()}"
    dedup_mean = float(np.add.accumulate(outcome[pick])[-1] / k)
    assert dedup_mean == _as_float(_get(syn, "dedup_mean")) == 3.5, f"site-deduplicated mean {dedup_mean!r}, expected 3.5"

    take = _weighted_take(score, ids, site, mult, k)
    assert take is not None, "weighted selection is undefined for multiplicities [2, 1, 0]"
    assert take.mass == _as_float(_get(syn, "mass")) == 2.5, f"selected mass {take.mass!r}, expected 2.5"
    assert take.taken.tolist() == [1.0, 0.0, 1.5, 0.0], f"mass per ranked variant {take.taken.tolist()}"
    assert float(np.add.accumulate(take.taken)[-1]) == take.mass, "taken mass does not equal the original denominator"
    weighted_mean = _weighted_mean(take, outcome)
    assert weighted_mean == _as_float(_get(syn, "weighted_mean")) == 3.2, f"weighted mean {weighted_mean!r}, expected 3.2"
    assert dedup_mean != weighted_mean, "the two shortlist estimands coincide on a case that separates them"

    ones = np.ones(3, dtype=np.int64)
    pick_one = _dedup_pick(score, ids, site, ones, k)
    take_one = _weighted_take(score, ids, site, ones, k)
    assert pick_one is not None and take_one is not None, "unit multiplicities left a shortlist undefined"
    assert float(np.add.accumulate(outcome[pick_one])[-1] / k) == _weighted_mean(take_one, outcome) == 3.0, (
        "estimands must agree at 3.0 when every site is drawn once"
    )

    single = np.array([0, 0, 1], dtype=np.int64)
    assert _dedup_pick(score, ids, site, single, k) is None, "one distinct id with k=2 must be undefined"
    lone = _weighted_take(score, ids, site, single, k)
    assert lone is not None and lone.mass == 0.5, f"weighted mass for a lone drawn site {lone}"
    assert lone.taken.tolist() == [0.0, 0.5, 0.0, 0.0], f"fractional mass {lone.taken.tolist()}, expected [0, 0.5, 0, 0]"
    assert _weighted_mean(lone, outcome) == 1.0, f"weighted mean {_weighted_mean(lone, outcome)!r}, expected 1.0"
    none = np.zeros(3, dtype=np.int64)
    assert _dedup_pick(score, ids, site, none, k) is None, "empty draw must leave the deduplicated list undefined"
    assert _weighted_take(score, ids, site, none, k) is None, "zero total multiplicity must leave the mass undefined"

    rep_ids = np.array(["a", "a", "b"])
    rep_score = np.array([2.0, 2.0, 1.0])
    rep_y = np.array([5.0, 5.0, 9.0])
    rep_site = np.array([0, 1, 2], dtype=np.int64)
    merged = _dedup_pick(rep_score, rep_ids, rep_site, np.ones(3, dtype=np.int64), 2)
    assert merged is not None and float(np.add.accumulate(rep_y[merged])[-1] / 2) == 7.0, "repeated id was not merged"
    repeated = _dedup_pick(rep_score, rep_ids, rep_site, np.array([1, 1, 0], dtype=np.int64), 2)
    assert repeated is None, "two rows of one id must count as one distinct id, so k=2 is undefined"


def test_global_ranks() -> None:
    x = np.array([10.0, 20.0, 20.0, 30.0, 15.0])
    y = np.array([1.0, 3.0, 2.0, 3.0, 0.0])
    m = np.array([[2.0, 1.0, 2.0, 1.0, 0.0]])
    rx, ry = _midranks(x, m)[0, :4], _midranks(y, m)[0, :4]
    assert rx.tolist() == [1.5, 4.0, 4.0, 6.0], f"weighted midranks of x {rx.tolist()}, expected [1.5, 4, 4, 6]"
    assert ry.tolist() == [1.5, 5.5, 3.5, 5.5], f"weighted midranks of y {ry.tolist()}, expected [1.5, 5.5, 3.5, 5.5]"
    da, db, w = rx - 3.5, ry - 3.5, m[0, :4]
    sums = (float((w * da * db).sum()), float((w * da * da).sum()), float((w * db * db).sum()))
    assert sums == (14.0, 15.0, 16.0), f"weighted rank sums (sab, saa, sbb) {sums}, expected (14, 15, 16)"
    rho = float(_weighted_rho(x, y, m)[0])
    assert abs(rho - 14.0 / math.sqrt(240.0)) <= _CLOSURE, f"weighted rho {rho!r}, expected 14 / sqrt(240)"

    counts = m[0].astype(np.int64)
    literal_x, literal_y = _literal_midranks(np.repeat(x, counts)), _literal_midranks(np.repeat(y, counts))
    assert np.array_equal(np.repeat(_midranks(x, m)[0], counts), literal_x), "weighted x midranks differ from repeated rows"
    assert np.array_equal(np.repeat(_midranks(y, m)[0], counts), literal_y), "weighted y midranks differ from repeated rows"
    assert literal_x.tolist() == [1.5, 1.5, 4.0, 4.0, 4.0, 6.0], f"literal midranks of x {literal_x.tolist()}"

    undefined = np.array(
        [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 3.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0, 0.0]]
    )
    got = _weighted_rho(x, y, undefined)
    assert np.all(np.isnan(got)), (
        f"degenerate draws gave {got.tolist()}; undefined for n < 2 or a vanishing rank variance"
    )

    sites = _eligible_sites(_raw_rows())
    s = sites.shape[0]
    px, py = sites[:, 12].copy(), sites[:, 13].copy()
    assert np.unique(py).size < py.size, "twice net credit has no ties, so the tie handling is not exercised"
    weights = _counts(_fixture_draws("draws_167.npy")[:200], s).astype(np.float64)
    assert np.all(weights.sum(axis=1) == float(s)), "a replicate does not total the original site count"
    ranks_x, ranks_y = _midranks(px, weights), _midranks(py, weights)
    for label, ranks in (("pairs_snr", ranks_x), ("twice_credit_delta_snr", ranks_y)):
        totals = (weights * ranks).sum(axis=1)
        assert np.all(totals == s * (s + 1) / 2), (
            f"{label}: weighted rank total at draw {int(np.argmax(totals != s * (s + 1) / 2))} differs from n(n+1)/2"
        )

    rho_all = _weighted_rho(px, py, weights)
    assert not np.isnan(rho_all).any(), f"draw {int(np.argmax(np.isnan(rho_all)))} is undefined"
    assert np.all(np.abs(rho_all) <= 1.0 + _CLOSURE), "weighted correlation outside [-1, 1]"
    reps = weights[0].astype(np.int64)
    lit_x, lit_y = _literal_midranks(np.repeat(px, reps)), _literal_midranks(np.repeat(py, reps))
    assert np.array_equal(np.repeat(ranks_x[0], reps), lit_x), "draw 0: weighted pairs_snr midranks differ from repeated rows"
    assert np.array_equal(np.repeat(ranks_y[0], reps), lit_y), "draw 0: weighted d2 midranks differ from repeated rows"
    literal = float(np.corrcoef(lit_x, lit_y)[0, 1])
    assert abs(float(rho_all[0]) - literal) <= _CLOSURE, f"draw 0: weighted rho {float(rho_all[0])!r} != repeated-row rho {literal!r}"
