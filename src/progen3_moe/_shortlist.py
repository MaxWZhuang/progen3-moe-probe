"""Rank ordering and the two shortlist reductions over rank-ordered columns."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .resampling import rounded_sum
from .types import FloatArray, IntArray


def order(ids: Sequence[str], scores: FloatArray, y: FloatArray, k: int) -> IntArray:
    """Permutation by descending score, ties by ascending unique id, after validating inputs and k."""
    n = len(ids)
    if n == 0 or len(set(ids)) != n:
        raise ValueError("ids must be unique and nonempty")
    for name, x in (("scores", scores), ("y", y)):
        if x.dtype != np.float64 or x.shape != (n,) or not np.isfinite(x).all():
            raise ValueError(f"{name} must be a finite float64 vector with one entry per id")
    if type(k) is not int or not 1 <= k <= n:
        raise ValueError("k must be an int in 1..n_ids")
    return np.lexsort((np.asarray(ids), -scores)).astype(np.int64, copy=False)


def weighted(values: FloatArray, weights: IntArray, k: int) -> FloatArray:
    """Mean of values over mass W k / N in rank order with a fractional boundary item, divided by that mass.

    Raises ValueError on int64 overflow of the cumulative counts or of W k. Rows with zero mass give NaN.
    """
    n = weights.shape[1]
    cum = np.add.accumulate(weights, axis=1)
    if cum.min(initial=0) < 0 or cum[:, -1].max(initial=0) > np.iinfo(np.int64).max // k:
        raise ValueError("cumulative weight counts overflow int64")
    mass = (cum[:, -1] * k) / n
    cum -= weights
    take = mass[:, None] - cum
    np.maximum(take, 0.0, out=take)
    np.minimum(take, weights, out=take)
    take *= values
    np.add.accumulate(take, axis=1, out=take)
    out = np.full(weights.shape[0], np.nan)
    np.divide(take[:, -1], mass, out=out, where=mass > 0.0)
    return out


def distinct(values: FloatArray, weights: IntArray, k: int) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Mean of values over the first k strictly positive-weight columns, whatever their multiplicity.

    Returns the means, NaN for rows with fewer than k positive columns, and the picked mask in rank order.
    """
    positive = weights > 0
    count = np.cumsum(positive, axis=1)
    picked = count <= k
    picked &= positive
    full = count[:, -1] >= k
    out = np.full(weights.shape[0], np.nan)
    chosen = picked[full]
    out[full] = rounded_sum(np.broadcast_to(values, chosen.shape)[chosen].reshape(-1, k)) / k
    return out, picked
