"""Precision-arm endpoints as site-resampled contrasts of concordance and rank correlation."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np

from ..resampling import draw_sites, interval, multiplicities, weighted_correlations
from ..types import Draws, FloatArray, IntArray, Interval
from .paired import SiteStatistics, site_interval, within_sites

PRECISION_ARMS: Final = ("A_32", "C_ctx32", "D_16", "C_ctx16", "E_fix", "C_num", "B_num", "D_16_dyn")

_ASSAYS: Final = frozenset(("AbundancePCA", "RAF1 BindingPCA", "MoCHI -ddG_f", "RAF1 -ddG_b"))
_EXTENDED_ASSAY: Final = "AbundancePCA"
_SEED: Final = 20260414
_BOOT: Final = 1000
_BOOT_EXTENDED: Final = 5000
_CONTRAST_ARMS: Final = ("D_16", "E_fix", "C_num", "B_num", "D_16_dyn")
_EXTENDED_ARMS: Final = ("D_16", "D_16_dyn")
_REFERENCE: Final = PRECISION_ARMS.index("A_32")
_CTX32: Final = PRECISION_ARMS.index("C_ctx32")
_ARM_16: Final = PRECISION_ARMS.index("D_16")
_CTX16: Final = PRECISION_ARMS.index("C_ctx16")


@dataclass(frozen=True, slots=True)
class PrecisionEndpoint:
    """One estimand of one assay with its resampled interval, arm None for cross-arm contrasts."""

    assay: str
    arm: str | None
    measure: str
    n_assayed: int
    n_eligible: int
    interval: Interval

    def __post_init__(self) -> None:
        if self.arm is not None and self.arm not in PRECISION_ARMS:
            raise ValueError("arm must be None or a precision arm")
        if not 1 <= self.n_eligible <= self.n_assayed:
            raise ValueError("n_eligible must lie in 1..n_assayed")


@dataclass(frozen=True, slots=True, eq=False)
class _Contrast:
    arm: str | None
    measure: str
    difference: FloatArray
    extended: bool


def _validate(
    positions: IntArray, outcomes: FloatArray, scores: Mapping[str, FloatArray], assay: str
) -> None:
    """Reject unsupported assays and misaligned, mistyped or non-finite inputs."""
    if assay not in _ASSAYS:
        raise ValueError("unsupported assay")
    if positions.dtype != np.int64 or positions.ndim != 1 or positions.size == 0:
        raise ValueError("positions must be a nonempty one-dimensional int64 array")
    if outcomes.dtype != np.float64 or outcomes.shape != positions.shape or np.isinf(outcomes).any():
        raise ValueError("outcomes must be float64, aligned with positions and free of infinities")
    if set(scores) != set(PRECISION_ARMS):
        raise ValueError("scores must be keyed by exactly the precision arms")
    columns = [scores[arm] for arm in PRECISION_ARMS]
    if any(v.dtype != np.float64 or v.shape != positions.shape or not np.isfinite(v).all() for v in columns):
        raise ValueError("scores must be finite float64 arrays aligned with positions")


def _contrasts(stats: SiteStatistics) -> tuple[_Contrast, ...]:
    """Per-site vectors U32, U16, their difference and the five arm contrasts against the reference."""
    w, rho = stats.concordance, stats.spearman
    u32 = w[:, _REFERENCE] - w[:, _CTX32]
    u16 = w[:, _ARM_16] - w[:, _CTX16]
    rho_gain = (rho[:, _ARM_16] - rho[:, _CTX16]) - (rho[:, _REFERENCE] - rho[:, _CTX32])
    cross = (
        _Contrast(None, "U32", u32, False),
        _Contrast(None, "U16", u16, False),
        _Contrast(None, "delta_U", u16 - u32, True),
        _Contrast(None, "delta_delta_rho_within", rho_gain, True),
    )
    within = tuple(
        _Contrast(arm, measure, matrix[:, col] - matrix[:, _REFERENCE], arm in _EXTENDED_ARMS)
        for arm, col in ((a, PRECISION_ARMS.index(a)) for a in _CONTRAST_ARMS)
        for measure, matrix in (("delta_W_within", w), ("delta_rho_within", rho))
    )
    return cross + within


def _local_endpoints(
    stats: SiteStatistics, assay: str, n_assayed: int, draws: Draws, extended: bool
) -> tuple[PrecisionEndpoint, ...]:
    """Site-resampled intervals on the shared frame, with its first rows reused for the short run."""
    n_eligible = int(stats.sizes.sum())
    frames = (draws[:_BOOT], draws) if extended else (draws[:_BOOT],)
    return tuple(
        PrecisionEndpoint(
            assay, c.arm, c.measure, n_assayed, n_eligible, site_interval(c.difference, frame)
        )
        for c in _contrasts(stats)
        for frame in (frames if c.extended else frames[:1])
    )


def _global_endpoints(
    assay: str, positions: IntArray, outcomes: FloatArray, x: FloatArray
) -> tuple[PrecisionEndpoint, ...]:
    """Change in global Spearman rho against the reference over all finite rows, resampling whole sites."""
    sites, inverse = np.unique(positions, return_inverse=True)
    n_units = int(sites.size)
    original = np.ones((1, outcomes.size), dtype=np.int64)
    counts = np.concatenate((original, multiplicities(draw_sites(n_units, _BOOT, _SEED))[:, inverse]))
    cols = (_REFERENCE, *(PRECISION_ARMS.index(a) for a in _CONTRAST_ARMS))
    rho_ref, *rho_arms = weighted_correlations(outcomes, [x[:, c] for c in cols], counts)
    n_rows = int(outcomes.size)
    return tuple(
        PrecisionEndpoint(
            assay, arm, "delta_rho_global", n_rows, n_rows, interval(float(d[0]), d[1:], n_units)
        )
        for arm, d in zip(_CONTRAST_ARMS, (r - rho_ref for r in rho_arms), strict=True)
    )


def precision_endpoints(
    positions: IntArray, outcomes: FloatArray, scores: Mapping[str, FloatArray], *, assay: str
) -> tuple[PrecisionEndpoint, ...]:
    """Within-site and global precision contrasts on finite outcomes of sites resampled with one seed."""
    _validate(positions, outcomes, scores, assay)
    finite = np.isfinite(outcomes)
    pos, y = positions[finite], outcomes[finite]
    if y.size == 0:
        raise ValueError("no finite outcomes")
    x: FloatArray = np.column_stack([scores[arm][finite] for arm in PRECISION_ARMS])
    stats = within_sites(pos, y, x)
    if stats.positions.size == 0:
        raise ValueError("no site has enough finite outcomes")
    extended = assay == _EXTENDED_ASSAY
    draws = draw_sites(int(stats.positions.size), _BOOT_EXTENDED if extended else _BOOT, _SEED)
    local = _local_endpoints(stats, assay, int(y.size), draws, extended)
    return local + _global_endpoints(assay, pos, y, x) if extended else local
