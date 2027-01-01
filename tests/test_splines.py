from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from progen3_moe.analysis.splines import Spline, spline_odds
from progen3_moe.types import FloatArray, IntArray

LAYERS = 2
DECISIONS = 1500
FULL_Q = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)


@dataclass(frozen=True, slots=True)
class Design:
    bio: NDArray[np.bool_]
    num: NDArray[np.bool_]
    site: IntArray
    domain: IntArray
    direction: IntArray
    distance: IntArray
    margin: FloatArray


def make_design(cap: float) -> Design:
    rng = np.random.default_rng(11)
    bio = rng.random((LAYERS, DECISIONS)) < 0.4
    rank = np.stack([rng.permutation(DECISIONS) + 1 for _ in range(LAYERS)]).astype(np.float64)
    prob = np.where(bio, 0.45, 0.2)
    num = (rng.random((LAYERS, DECISIONS)) < prob) & (rank <= cap * DECISIONS)
    return Design(
        bio,
        num,
        (np.arange(DECISIONS) // 5 * 7 + 3).astype(np.int64),
        rng.integers(0, 2, DECISIONS).astype(np.int64),
        rng.integers(0, 2, DECISIONS).astype(np.int64),
        rng.integers(1, 40, DECISIONS).astype(np.int64),
        rank,
    )


def fit(d: Design, reduced: bool = False) -> Spline:
    return spline_odds(
        d.bio, d.num, d.site, d.domain, d.direction, d.distance, (d.margin,), reduced=reduced
    )


def raw_newton(d: Design) -> tuple[float, float]:
    n = LAYERS * DECISIONS
    x = np.log(d.margin.ravel() + 1e-8)
    cuts = np.unique(np.quantile(x, FULL_Q))
    layer = np.repeat(np.arange(LAYERS), DECISIONS)
    cols = [
        np.ones(n),
        d.bio.ravel().astype(float),
        np.tile(d.direction, LAYERS).astype(float),
        np.tile(d.domain, LAYERS).astype(float),
        np.log1p(np.tile(d.distance, LAYERS).astype(float)),
        (layer == 1).astype(float),
        x,
        *(np.maximum(x - c, 0) for c in cuts),
    ]
    design = np.stack(cols, axis=1)
    y = d.num.ravel().astype(float)
    beta = np.zeros(design.shape[1])
    for _ in range(60):
        prob = 1 / (1 + np.exp(-design @ beta))
        hess = design.T @ (design * (prob * (1 - prob))[:, None])
        beta += np.linalg.solve(hess, design.T @ (y - prob))
    prob = 1 / (1 + np.exp(-design @ beta))
    hess = design.T @ (design * (prob * (1 - prob))[:, None])
    influence = (y - prob) * (design @ np.linalg.inv(hess)[:, 1])
    _, codes = np.unique(d.site, return_inverse=True)
    sums = np.bincount(np.tile(codes, LAYERS), weights=influence)
    g, p = len(sums), design.shape[1]
    se = float(np.sqrt(sums @ sums * g / (g - 1) * (n - 1) / (n - p)))
    return float(beta[1]), se


def test_positive_effect_matches_raw_newton() -> None:
    d = make_design(1.0)
    out = fit(d)
    log_or, se = raw_newton(d)
    assert out.converged and out.reason is None and out.zero_events == ()
    assert out.odds is not None and out.lo is not None and out.hi is not None
    assert out.cluster_se is not None
    assert 1.0 < out.lo < out.odds < out.hi
    assert np.isclose(np.log(out.odds), log_or, atol=1e-5)
    assert np.isclose(out.cluster_se, se, rtol=1e-4)
    assert np.isclose(out.lo, np.exp(log_or - 1.96 * se), rtol=1e-4)


def test_full_knots_separate_while_reduced_fits() -> None:
    d = make_design(0.7)
    full = fit(d)
    x = np.log(d.margin.ravel() + 1e-8)
    cuts = np.unique(np.quantile(x, FULL_Q))
    events = d.num.ravel()
    expected = tuple(int((x > c).sum()) for c in cuts if not events[x > c].any())
    assert expected == tuple(int((x > c).sum()) for c in cuts[-2:])
    assert not full.converged
    assert full.zero_events == expected
    assert full.odds is None and full.cluster_se is None and full.lo is None and full.hi is None
    reduced = fit(d, reduced=True)
    assert reduced.converged and reduced.zero_events == ()
    assert reduced.odds is not None and reduced.odds > 1.0


def test_inputs_are_not_mutated() -> None:
    d = make_design(1.0)
    before = (d.margin.copy(), d.num.copy(), d.site.copy())
    fit(d)
    assert np.array_equal(before[0], d.margin)
    assert np.array_equal(before[1], d.num)
    assert np.array_equal(before[2], d.site)


def test_gapped_site_labels_match_contiguous() -> None:
    d = make_design(1.0)
    _, codes = np.unique(d.site, return_inverse=True)
    other = Design(d.bio, d.num, codes.astype(np.int64), d.domain, d.direction, d.distance, d.margin)
    a, b = fit(d), fit(other)
    assert a.cluster_se == b.cluster_se and a.odds == b.odds


def test_invalid_inputs_raise() -> None:
    d = make_design(1.0)
    m = (d.margin,)

    with pytest.raises(ValueError):
        spline_odds(d.bio, d.num[:, :-1], d.site, d.domain, d.direction, d.distance, m)
    with pytest.raises(ValueError):
        spline_odds(d.bio, d.num, d.site, d.domain, d.direction, d.distance, ())
    with pytest.raises(ValueError):
        spline_odds(
            d.bio, d.num, d.site, d.domain, d.direction, d.distance, (d.margin, d.margin, d.margin)
        )
    with pytest.raises(ValueError):
        spline_odds(d.bio, d.num, d.site, d.domain, d.direction, d.distance, (-d.margin,))
    with pytest.raises(ValueError):
        spline_odds(d.bio, d.num, d.site, d.domain, d.direction, d.distance, (d.margin[:, :-1],))
    with pytest.raises(ValueError):
        spline_odds(d.bio, d.num, d.site, d.domain + 1, d.direction, d.distance, m)
    with pytest.raises(ValueError):
        zero_distance = np.zeros(DECISIONS, dtype=np.int64)
        spline_odds(d.bio, d.num, d.site, d.domain, d.direction, zero_distance, m)
    with pytest.raises(ValueError):
        zero_site = np.zeros(DECISIONS, dtype=np.int64)
        spline_odds(d.bio, d.num, zero_site, d.domain, d.direction, d.distance, m)
    with pytest.raises(ValueError):
        spline_odds(d.bio, np.zeros_like(d.num), d.site, d.domain, d.direction, d.distance, m)
    with pytest.raises(ValueError):
        spline_odds(np.ones_like(d.bio), d.num, d.site, d.domain, d.direction, d.distance, m)
    with pytest.raises(ValueError):
        nan_margin = (np.full_like(d.margin, np.nan),)
        spline_odds(d.bio, d.num, d.site, d.domain, d.direction, d.distance, nan_margin)
