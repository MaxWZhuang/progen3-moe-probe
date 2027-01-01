"""Site-level 2x2 contingency tables and Mantel-Haenszel association with site resampling."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..resampling import multiplicities
from ..types import Draws, FloatArray, IntArray
from .confounds import Estimate, summarize

_SLICE = 40


@dataclass(frozen=True, slots=True)
class Association:
    """Mantel-Haenszel odds and risk ratios with support counts; fractions are NaN on empty tables."""

    odds: Estimate
    risk: Estimate
    occupied: int
    overlap_strata: int
    overlap_fraction: float
    events_supported: int
    informative_fraction: float

    def __post_init__(self) -> None:
        if min(self.occupied, self.overlap_strata, self.events_supported) < 0:
            raise ValueError("support counts must be nonnegative")
        if self.overlap_strata > self.occupied:
            raise ValueError("overlap strata cannot exceed occupied strata")
        for fraction in (self.overlap_fraction, self.informative_fraction):
            if not (np.isnan(fraction) or 0.0 <= fraction <= 1.0):
                raise ValueError("fractions must lie in [0, 1] or be NaN")


def _flags(biological: NDArray[np.bool_], numerical: NDArray[np.bool_]) -> tuple[int, int]:
    if biological.dtype != np.bool_ or numerical.dtype != np.bool_:
        raise ValueError("flip arrays must be boolean")
    if biological.ndim != 2 or biological.shape != numerical.shape or biological.size == 0:
        raise ValueError("flip arrays must be nonempty matrices of equal shape")
    return int(biological.shape[0]), int(biological.shape[1])


def _labels(values: IntArray, n: int, name: str, levels: int | None) -> IntArray:
    if values.ndim != 1 or values.size != n or values.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer vector aligned with the decisions")
    if levels is not None and (values.min() < 0 or values.max() >= levels):
        raise ValueError(f"{name} must take values in [0, {levels})")
    return values.astype(np.int64)


def _margin_codes(margins: tuple[FloatArray, ...], bins: int, shape: tuple[int, int]) -> IntArray:
    codes = np.zeros(shape, dtype=np.int64)
    for margin in margins:
        rows = [
            np.searchsorted(np.quantile(row, np.arange(1, bins) / bins), row, side="right")
            if bins > 1
            else np.zeros(row.size, dtype=np.int64)
            for row in margin
        ]
        codes = codes * bins + np.stack(rows).astype(np.int64)
    return codes


def contingency(
    biological: NDArray[np.bool_],
    numerical: NDArray[np.bool_],
    site: IntArray,
    domain: IntArray,
    margins: tuple[FloatArray, ...] = (),
    bins: int = 1,
    *,
    direction: IntArray | None = None,
) -> FloatArray:
    """Counts (site, stratum, [00,01,10,11]) of (biological, numerical) flips.

    Strata are layer x domain x optional direction x per-layer margin quantile bins; with no
    margins, bins=1 and no direction all layers and domains pool into one stratum.
    """
    layers, n = _flags(biological, numerical)
    if len(margins) > 2 or bins < 1 or (not margins and bins != 1):
        raise ValueError("expected at most two margins, bins >= 1, and bins = 1 without margins")
    for margin in margins:
        if margin.dtype != np.float64 or margin.shape != (layers, n):
            raise ValueError("margins must be float64 matrices shaped like the flip arrays")
        if not np.isfinite(margin).all() or (margin < 0).any():
            raise ValueError("margins must be finite and nonnegative")
    levels, idx = np.unique(_labels(site, n, "site", None), return_inverse=True)
    idx = idx.reshape(-1).astype(np.int64)
    sites = int(levels.size)
    cell = biological.astype(np.int64) * 2 + numerical
    if not margins and bins == 1 and direction is None:
        strata = 1
        key = idx[None, :] * 4 + cell
    else:
        dom = _labels(domain, n, "domain", 2)
        way = np.zeros(n, dtype=np.int64) if direction is None else _labels(direction, n, "direction", 2)
        arms = 1 if direction is None else 2
        width = bins ** len(margins)
        codes = _margin_codes(margins, bins, (layers, n))
        layer = np.arange(layers, dtype=np.int64)[:, None]
        stratum = ((layer * 2 + dom[None, :]) * arms + way[None, :]) * width + codes
        strata = layers * 2 * arms * width
        key = (idx[None, :] * strata + stratum) * 4 + cell
    flat = np.bincount(key.ravel(), minlength=sites * strata * 4)
    return flat.reshape(sites, strata, 4).astype(np.float64)


def _ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    out = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _ratios(tables: FloatArray) -> tuple[FloatArray, FloatArray]:
    a, b, c, d = np.moveaxis(tables, -1, 0)
    size = (a + b + c + d).clip(1)

    def total(x: FloatArray) -> FloatArray:
        return np.asarray(np.sum(x / size, axis=-1), dtype=np.float64)

    return (
        _ratio(total(a * d), total(b * c)),
        _ratio(total(d * (a + b)), total(b * (c + d))),
    )


def mantel_haenszel(counts: FloatArray, draws: Draws) -> Association:
    """Mantel-Haenszel odds sum(ad/n)/sum(bc/n) and risk sum(d(a+b)/n)/sum(b(c+d)/n), n = max(a+b+c+d, 1).

    Intervals resample sites by multiplicity; undefined ratios are NaN and excluded from quantiles.
    """
    if counts.ndim != 3 or counts.shape[2] != 4 or counts.size == 0 or counts.dtype != np.float64:
        raise ValueError("counts must be a nonempty float64 array of shape (sites, strata, 4)")
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("counts must be finite nonnegative integers")
    sites = counts.shape[0]
    weights = multiplicities(draws)
    if weights.shape[1] != sites:
        raise ValueError("draw width must equal the number of sites")
    flat = counts.reshape(sites, -1)
    pooled = flat.sum(axis=0).reshape(-1, 4)
    odds, risk = (float(x[0]) for x in _ratios(pooled[None]))
    pieces = [
        _ratios((chunk @ flat).reshape(len(chunk), -1, 4))
        for chunk in np.array_split(weights.astype(np.float64), max(len(weights) // _SLICE, 1))
    ]
    a, b, c, d = pooled.T
    overlap = ((a + b) > 0) & ((c + d) > 0)
    informative = overlap & ((a + c) > 0) & ((b + d) > 0)
    total = pooled.sum()
    return Association(
        odds=summarize(odds, np.concatenate([p[0] for p in pieces])),
        risk=summarize(risk, np.concatenate([p[1] for p in pieces])),
        occupied=int((pooled.sum(axis=1) > 0).sum()),
        overlap_strata=int(overlap.sum()),
        overlap_fraction=float(pooled[overlap].sum() / total) if total > 0 else float("nan"),
        events_supported=int((b + d)[overlap].sum()),
        informative_fraction=float(pooled[informative].sum() / total) if total > 0 else float("nan"),
    )
