"""Precision factorial decomposition and paired shift over whole-site resampling."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ..metrics import FACTORIAL_COLUMNS, factorial
from ..resampling import interval, multiplicities, rounded_sum
from ..types import Draws, FloatArray, IntArray, Interval

_A, _B, _C, _D, _E, _P, _CD, _BD = range(8)
_TOL = 1e-12
_INTERACTION = FACTORIAL_COLUMNS.index("interaction_nll")
_TERMS = (
    *FACTORIAL_COLUMNS,
    "interaction_ll",
    "t1_protection",
    "t2_residual_drift_and_weight_gap",
    "t3_fixed_route_bf16_noise",
    "total_ll_diff",
)
_CHAINS = ((_E, _P, _C), (_P, _CD, _C), (_B, _BD, _A), (_D, _E, _P, _CD, _A))


@dataclass(frozen=True, slots=True)
class Decomposition:
    """Site-bootstrap means of the factorial and telescoping terms, and ratio = sum(route_fwd) / sum(excess_total)."""

    terms: Mapping[str, Interval]
    ratio: Interval
    interpretable: bool
    max_closure: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.max_closure < _TOL:
            raise ValueError("max_closure must lie in [0, 1e-12)")


@dataclass(frozen=True, slots=True)
class Shift:
    """Mean of a paired difference, linear 2.5%/97.5% quantiles of site-bootstrap means, and sign counts."""

    estimate: float
    lo: float
    hi: float
    positive: int
    negative: int
    zero: int

    def __post_init__(self) -> None:
        if min(self.positive, self.negative, self.zero) < 0 or self.positive + self.negative + self.zero < 1:
            raise ValueError("sign counts must be nonnegative with positive total")
        if self.lo > self.hi:
            raise ValueError("lo must not exceed hi")


def _blocks(site: IntArray, n: int, draws: Draws) -> tuple[IntArray, IntArray]:
    """Sorted-site inverse index and multiplicities; draws width must equal the number of distinct sites."""
    if site.ndim != 1 or site.shape[0] != n or site.dtype != np.int64:
        raise ValueError("site must be an int64 vector with one entry per row")
    _, inverse, counts = np.unique(site, return_inverse=True, return_counts=True)
    if draws.ndim != 2 or draws.shape[1] != counts.size:
        raise ValueError("draws width must equal the number of distinct sites")
    return inverse.astype(np.int64), counts.astype(np.int64)


def _steps(ll: FloatArray, cols: list[int]) -> tuple[FloatArray, FloatArray]:
    """Adjacent differences x[l] - x[r] along cols and |sum(steps) - (first - last)| per row, summed exactly."""
    chain = ll[:, cols]
    steps = chain[:, :-1] - chain[:, 1:]
    return steps, np.abs(rounded_sum(steps) - (chain[:, 0] - chain[:, -1]))


def decompose(ll: FloatArray, site: IntArray, draws: Draws, *, donor: bool = False) -> Decomposition:
    """Factorial and 3-term telescoping means with whole-site bootstrap; donor selects (BD, CD) for (B, C)."""
    if ll.ndim != 2 or ll.dtype != np.float64 or ll.shape[1] not in (5, 8) or ll.shape[0] < 1:
        raise ValueError("ll must be a nonempty float64 array of shape (n, 5) or (n, 8)")
    if not np.isfinite(ll).all():
        raise ValueError("ll must be finite")
    if donor and ll.shape[1] != 8:
        raise ValueError("donor requires eight columns")
    n = ll.shape[0]
    inverse, counts = _blocks(site, n, draws)
    m = int(counts.size)
    b, c = (_BD, _CD) if donor else (_B, _C)
    nll = factorial(ll[:, [_A, b, c, _D]])
    steps, residual = _steps(ll, [_D, _E, c, _A])
    closure = float(residual.max())
    if ll.shape[1] == 8:
        closure = max(closure, *(float(_steps(ll, list(chain))[1].max()) for chain in _CHAINS))
    if not closure < _TOL:
        raise ValueError("telescoping residual exceeds 1e-12")
    terms = np.concatenate(
        [nll, -nll[:, _INTERACTION, None], steps, (ll[:, _D] - ll[:, _A])[:, None]], axis=1
    )

    order = np.argsort(inverse, kind="stable")
    rank = inverse[order]
    pos = np.arange(n) - (np.cumsum(counts) - counts)[rank]
    padded = np.zeros((len(_TERMS), m, int(counts.max())), dtype=np.float64)
    padded[:, rank, pos] = terms[order].T
    block_sum = rounded_sum(padded.reshape(-1, padded.shape[2])).reshape(len(_TERMS), m)
    mult = multiplicities(draws)
    size = mult @ counts
    sums = {name: rounded_sum(mult * block_sum[k]) for k, name in enumerate(_TERMS)}
    full = {name: math.fsum(terms[:, k].tolist()) for k, name in enumerate(_TERMS)}

    out = {name: interval(full[name] / n, sums[name] / size, m) for name in _TERMS}
    total, forward = sums["excess_total"], sums["route_fwd"]
    replicates = np.divide(forward, total, out=np.full(total.shape, np.nan), where=total != 0.0)
    denominator = full["excess_total"]
    point = full["route_fwd"] / denominator if denominator != 0.0 else math.nan
    head = out["excess_total"]
    return Decomposition(
        terms=MappingProxyType(out),
        ratio=interval(point, replicates, m),
        interpretable=bool(head.estimate > 0.0 and head.ci_low > 0.0),
        max_closure=closure,
    )


def shift(delta: FloatArray, site: IntArray, draws: Draws) -> Shift:
    """Mean of delta; quantiles of expanded-weight bootstrap means weights @ delta / sum(weights); sign counts."""
    if delta.ndim != 1 or delta.dtype != np.float64 or delta.size < 1:
        raise ValueError("delta must be a nonempty float64 vector")
    if not np.isfinite(delta).all():
        raise ValueError("delta must be finite")
    inverse, _ = _blocks(site, delta.size, draws)
    weights = multiplicities(draws).astype(np.float64)[:, inverse]
    means = weights @ delta / weights.sum(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return Shift(
        estimate=float(np.mean(delta)),
        lo=float(lo),
        hi=float(hi),
        positive=int((delta > 0).sum()),
        negative=int((delta < 0).sum()),
        zero=int((delta == 0).sum()),
    )
