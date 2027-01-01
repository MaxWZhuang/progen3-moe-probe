"""Typed array aliases and frozen value records."""

from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Draws = NDArray[np.uint16]
Direction = Literal["fwd", "rev"]
Arm = Literal[
    "A_32",
    "B_num",
    "C_num",
    "D_16",
    "E_fix",
    "C_num_fp32w",
    "C_num_donorW",
    "B_num_donorW",
]
# Frozen on-disk order of the stored likelihood columns.
ARM_ORDER: Final[tuple[Arm, ...]] = (
    "A_32", "B_num", "C_num", "D_16", "E_fix", "C_num_fp32w", "C_num_donorW", "B_num_donorW"
)


@dataclass(frozen=True, slots=True)
class Interval:
    """Replicate summary: se is the ddof=1 SD, [ci_low, ci_high] the type-7 2.5%/97.5% quantiles."""

    estimate: float
    se: float
    ci_low: float
    ci_high: float
    n_boot: int
    n_valid_draws: int
    n_degenerate_draws: int
    n_units: int

    def __post_init__(self) -> None:
        if self.n_boot < 0 or self.n_valid_draws < 0 or self.n_degenerate_draws < 0:
            raise ValueError("draw counts must be nonnegative")
        if self.n_valid_draws + self.n_degenerate_draws != self.n_boot:
            raise ValueError("valid and degenerate draws must sum to n_boot")
        if self.n_units < 1:
            raise ValueError("n_units must be positive")


@dataclass(frozen=True, slots=True, eq=False)
class PairSummary:
    """Per-position integer pair tables with pair counts and twice-delta totals."""

    positions: IntArray
    tables: IntArray
    snr_pairs: IntArray
    snr_twice_delta: IntArray

    def __post_init__(self) -> None:
        for name in ("positions", "tables", "snr_pairs", "snr_twice_delta"):
            if getattr(self, name).dtype != np.int64:
                raise ValueError(f"{name} must have dtype int64")
        n = self.positions.shape[0] if self.positions.ndim == 1 else -1
        if n < 0:
            raise ValueError("positions must be one-dimensional")
        if self.tables.ndim < 1 or self.tables.shape[0] != n:
            raise ValueError("tables must have one leading row per position")
        if self.snr_pairs.shape != (n,) or self.snr_twice_delta.shape != (n,):
            raise ValueError("snr arrays must have shape (n_positions,)")
