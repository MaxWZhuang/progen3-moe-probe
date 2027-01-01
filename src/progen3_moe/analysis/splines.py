"""Additive linear-spline logistic regression with site-clustered sandwich errors."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from progen3_moe.types import FloatArray, IntArray

_BoolArray = NDArray[np.bool_]

_FULL_Q = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
_REDUCED_Q = _FULL_Q[:5]
_CHUNK = 32768
_MAX_ITER = 70


@dataclass(frozen=True, slots=True)
class Spline:
    """Fit outcome; odds, bounds and standard error are None unless converged."""

    converged: bool
    iterations: int
    cluster_se: float | None
    odds: float | None
    lo: float | None
    hi: float | None
    zero_events: tuple[int, ...]
    reason: str | None

    def __post_init__(self) -> None:
        if self.iterations < 0:
            raise ValueError("iterations must be nonnegative")
        fields = (self.cluster_se, self.odds, self.lo, self.hi)
        if self.converged != all(v is not None for v in fields):
            raise ValueError("estimates are present exactly when converged")
        if self.converged and self.zero_events:
            raise ValueError("converged fit has no zero-event hinge")


def _failed(iterations: int, zero_events: tuple[int, ...], reason: str) -> Spline:
    return Spline(
        converged=False,
        iterations=iterations,
        cluster_se=None,
        odds=None,
        lo=None,
        hi=None,
        zero_events=zero_events,
        reason=reason,
    )


def _binary(values: IntArray, name: str, decisions: int) -> FloatArray:
    arr = np.asarray(values)
    if arr.shape != (decisions,) or not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must be a binary vector over decisions")
    return arr.astype(np.float64)


def _margin_columns(
    x: FloatArray, event: _BoolArray, reduced: bool
) -> tuple[list[FloatArray], list[int]]:
    cuts = np.unique(np.quantile(x, _REDUCED_Q if reduced else _FULL_Q))
    tail = x[:, None] > cuts[None, :]
    counts = tail.sum(axis=0)
    silent = (counts > 0) & ~(tail & event[:, None]).any(axis=0)
    inner = cuts[(cuts > x.min()) & (cuts < x.max())]
    cols = [x, *(np.maximum(x - cut, 0.0) for cut in inner)]
    return cols, [int(c) for c in counts[silent]]


def spline_odds(
    biological: _BoolArray,
    numerical: _BoolArray,
    site: IntArray,
    domain: IntArray,
    direction: IntArray,
    distance: IntArray,
    margins: tuple[FloatArray, ...],
    *,
    reduced: bool = False,
) -> Spline:
    """Odds ratio of numerical change (response) on biological change (focal predictor).

    Logistic IRLS, additive in log margins; site-clustered sandwich, g/(g-1) and (n-1)/(n-p).
    Zero-event hinges forbid a fit. Bitwise replay requires single-thread BLAS.
    """
    bio = np.asarray(biological)
    num = np.asarray(numerical)
    if bio.dtype != np.bool_ or num.dtype != np.bool_ or bio.ndim != 2 or bio.shape != num.shape:
        raise ValueError("biological and numerical must be boolean arrays of shape (layers, decisions)")
    layers, decisions = bio.shape
    if layers < 1 or decisions < 2:
        raise ValueError("empty design")
    if len(margins) not in (1, 2):
        raise ValueError("one or two margins required")
    site_arr = np.asarray(site)
    dist = np.asarray(distance, dtype=np.float64)
    if site_arr.shape != (decisions,) or site_arr.dtype.kind not in "iu":
        raise ValueError("site must be an integer vector over decisions")
    if dist.shape != (decisions,) or not (np.isfinite(dist).all() and (dist > 0).all()):
        raise ValueError("distance must be positive and finite")
    dom = _binary(domain, "domain", decisions)
    dirn = _binary(direction, "direction", decisions)
    raw: list[FloatArray] = []
    for m in margins:
        arr = np.asarray(m, dtype=np.float64)
        if arr.shape != bio.shape or not (np.isfinite(arr).all() and (arr >= 0).all()):
            raise ValueError("margins must be finite, nonnegative, shaped (layers, decisions)")
        raw.append(arr.ravel())
    _, codes = np.unique(site_arr, return_inverse=True)
    groups = int(codes.max()) + 1
    if groups < 2:
        raise ValueError("at least two sites required")
    y = num.ravel().astype(np.float64)
    n = y.size
    rate = y.mean()
    if rate in (0.0, 1.0) or bio.all() or not bio.any():
        raise ValueError("outcome and biological indicator must each vary")
    event = num.ravel()
    layer_index = np.repeat(np.arange(layers), decisions)
    cols: list[FloatArray] = [
        np.ones(n),
        bio.ravel().astype(np.float64),
        np.tile(dirn, layers),
        np.tile(dom, layers),
        np.log1p(np.tile(dist, layers)),
    ]
    cols.extend((layer_index == j).astype(np.float64) for j in range(1, layers))
    zero: list[int] = []
    for v in raw:
        extra, silent = _margin_columns(np.log(v + 1e-8), event, reduced)
        cols.extend(extra)
        zero.extend(silent)
    if zero:
        return _failed(0, tuple(zero), "zero-event hinge: quasi-separation")
    design = np.stack(cols, axis=1)
    p = design.shape[1]
    if n <= p:
        raise ValueError("fewer observations than parameters")
    scale = design[:, 1:].std(axis=0)
    if not (scale > 0).all():
        raise ValueError("constant feature")
    design[:, 1:] = (design[:, 1:] - design[:, 1:].mean(axis=0)) / scale
    beta = np.zeros(p)
    beta[0] = np.log(rate / (1 - rate))
    eta = design @ beta
    for iteration in range(_MAX_ITER):
        prob = 1 / (1 + np.exp(-np.clip(eta, -40, 40)))
        residual = y - prob
        w = prob * (1 - prob)
        hess = np.zeros((p, p))
        for start in range(0, n, _CHUNK):
            sl = slice(start, start + _CHUNK)
            hess += design[sl].T @ (w[sl, None] * design[sl])
        step = np.linalg.solve(hess, design.T @ residual)
        if np.abs(step).max() < 1e-7:
            break
        jump = design @ step
        old = np.logaddexp(0.0, eta).sum() - y @ eta
        factor = 1.0
        while factor > 2.0**-24:
            trial = eta + factor * jump
            if np.logaddexp(0.0, trial).sum() - y @ trial <= old + 1e-9:
                break
            factor *= 0.5
        else:
            return _failed(iteration + 1, (), "line search failed")
        beta += factor * step
        eta = trial
    else:
        return _failed(_MAX_ITER, (), "iteration limit reached")
    influence = residual * (design @ np.linalg.inv(hess)[:, 1]) / scale[0]
    sums = np.bincount(np.tile(codes, layers), weights=influence)
    var = sums @ sums * groups / (groups - 1) * (n - 1) / (n - p)
    if not np.isfinite(var) or var < 0:
        return _failed(iteration + 1, (), "undefined variance")
    se = float(np.sqrt(var))
    log_or = float(beta[1] / scale[0])
    return Spline(
        converged=True,
        iterations=iteration + 1,
        cluster_se=se,
        odds=float(np.exp(log_or)),
        lo=float(np.exp(log_or - 1.96 * se)),
        hi=float(np.exp(log_or + 1.96 * se)),
        zero_events=(),
        reason=None,
    )
