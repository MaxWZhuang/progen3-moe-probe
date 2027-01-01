"""Exact within-panel preference inference, residue windows and pooled scores."""

from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np

from ..types import Direction, FloatArray, IntArray

_N = 13
_N_TOP = 9
_N_LOW = _N - _N_TOP
_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class Preference:
    """Exact two-sided preference statistics of a score against a panel outcome."""

    W: float
    W_p_two_sided: float
    rho: float
    rho_p_two_sided: float
    auroc: float
    auroc_p_two_sided: float
    mann_whitney_u: float
    comparable_pairs: int
    n_distinct_labelings: int
    n_splits: int

    def __post_init__(self) -> None:
        ps = (self.W_p_two_sided, self.rho_p_two_sided, self.auroc_p_two_sided)
        if not all(0.0 <= p <= 1.0 for p in ps):
            raise ValueError("p-values must lie in [0, 1]")
        if min(self.comparable_pairs, self.n_distinct_labelings, self.n_splits) < 1:
            raise ValueError("counts must be positive")


def _vector(x: FloatArray, name: str) -> FloatArray:
    if x.dtype != np.float64 or x.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional float64 array")
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite")
    return x


def _osum(a: FloatArray) -> FloatArray:
    """Row sums by ordered left-to-right accumulation."""
    return np.add.accumulate(a, axis=1)[:, -1]


def _midranks(v: FloatArray) -> FloatArray:
    """Ranks 1..n with tied runs given the mean of their ranks."""
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    ranks = (upper - cnt).astype(np.float64) + 0.5 * (cnt + 1.0)
    return ranks[inv.reshape(-1)]


def _place(fill: float, values: FloatArray, positions: IntArray) -> FloatArray:
    """Rows equal to `fill` except `values[k]` at column `positions[r, k]`."""
    out = np.full((positions.shape[0], _N), fill)
    out[np.arange(positions.shape[0])[:, None], positions] = values
    return out


def _concordance(y: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Per-row W over pairs i < j with y_i != y_j, score ties credited 1/2; returns (W, pair count)."""
    i, j = np.triu_indices(s.size, 1)
    dy = y[:, i] - y[:, j]
    ds = s[i] - s[j]
    comparable = dy != 0.0
    credit = np.where(np.sign(dy) * np.sign(ds) > 0.0, 1.0, np.where(ds == 0.0, 0.5, 0.0))
    pairs = comparable.sum(axis=1).astype(np.float64)
    return _osum(np.where(comparable, credit, 0.0)) / pairs, pairs


def _pearson(a: FloatArray, b: FloatArray) -> FloatArray:
    """Pearson correlation of rows of `a` with `b` after centering at (n + 1) / 2."""
    centre = 0.5 * (b.size + 1.0)
    ca = a - centre
    cb = (b - centre)[None, :]
    return _osum(ca * cb) / np.sqrt(_osum(ca * ca) * _osum(cb * cb))


def _p_two_sided(null: FloatArray, observed: float, centre: float) -> float:
    """Fraction of null values with |null - centre| >= |observed - centre| - 1e-12."""
    hits = np.abs(null - centre) >= abs(observed - centre) - _TOL
    return int(np.count_nonzero(hits)) / null.size


def exact_preference(outcome: FloatArray, score: FloatArray) -> Preference:
    """Exact label-permutation inference for 13 outcomes: nine tied maxima, four distinct lower values."""
    y = _vector(outcome, "outcome")
    s = _vector(score, "score")
    if y.size != _N or s.size != _N:
        raise ValueError(f"outcome and score must have length {_N}")
    top = y.max()
    is_top = y == top
    low = np.flatnonzero(~is_top)
    if low.size != _N_LOW or np.unique(y[low]).size != _N_LOW:
        raise ValueError("outcome must have nine tied maxima and four distinct lower values")
    if s.max() == s.min():
        raise ValueError("score must vary")

    ry = _midranks(y)
    rs = _midranks(s)
    positions = np.array(list(permutations(range(_N), _N_LOW)), dtype=np.int64)
    w_null, _ = _concordance(_place(top, y[low], positions), s)
    rho_null = _pearson(_place(ry[is_top][0], ry[low], positions), rs)
    w_obs, pairs = _concordance(y[None, :], s)
    rho_obs = _pearson(ry[None, :], rs)

    splits = np.array(list(combinations(range(_N), _N_LOW)), dtype=np.int64)
    base = 0.5 * _N_TOP * (_N_TOP + 1.0)
    u_null = _osum(rs[None, :])[0] - _osum(rs[splits]) - base
    u_obs = float(_osum(rs[is_top][None, :])[0] - base)
    den = float(_N_TOP * _N_LOW)

    return Preference(
        W=float(w_obs[0]),
        W_p_two_sided=_p_two_sided(w_null, float(w_obs[0]), 0.5),
        rho=float(rho_obs[0]),
        rho_p_two_sided=_p_two_sided(rho_null, float(rho_obs[0]), 0.0),
        auroc=u_obs / den,
        auroc_p_two_sided=_p_two_sided(u_null / den, u_obs / den, 0.5),
        mann_whitney_u=u_obs,
        comparable_pairs=int(pairs[0]),
        n_distinct_labelings=positions.shape[0],
        n_splits=splits.shape[0],
    )


def window(direction: Direction, first: int = 1, last: int = 56, *, blind: bool = False) -> IntArray:
    """Joint downstream residues: fwd 46..last ascending, rev 19..first descending; blind fwd 26..44, rev 44..26."""
    if direction not in ("fwd", "rev"):
        raise ValueError("direction must be 'fwd' or 'rev'")
    if not 1 <= first <= 19 or not 46 <= last <= 56:
        raise ValueError("require 1 <= first <= 19 and 46 <= last <= 56")
    if blind:
        return np.arange(26, 45, dtype=np.int64) if direction == "fwd" else np.arange(44, 25, -1, dtype=np.int64)
    if direction == "fwd":
        return np.arange(46, last + 1, dtype=np.int64)
    return np.arange(19, first - 1, -1, dtype=np.int64)


def pooled_scores(raw_ll: FloatArray, parent_ll: FloatArray, parents: IntArray) -> FloatArray:
    """Raw log-likelihood across several parents; raw minus the single shared anchor within one parent."""
    raw = _vector(raw_ll, "raw_ll")
    anchor = _vector(parent_ll, "parent_ll")
    if parents.ndim != 1 or not np.issubdtype(parents.dtype, np.integer):
        raise ValueError("parents must be a one-dimensional integer array")
    if not raw.size == anchor.size == parents.size or raw.size == 0:
        raise ValueError("raw_ll, parent_ll and parents must be nonempty and aligned")
    _, first, inverse = np.unique(parents, return_index=True, return_inverse=True)
    if not np.array_equal(anchor[first][inverse.reshape(-1)], anchor):
        raise ValueError("parent_ll must be constant within each parent")
    if first.size > 1:
        return raw.copy()
    return np.asarray(raw - anchor[0], dtype=np.float64)
