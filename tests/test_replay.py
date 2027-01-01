from __future__ import annotations

from dataclasses import replace
from functools import cache
from typing import get_args

import pytest
import torch

from progen3_moe.model import Config, ProGen3
from progen3_moe.replay import Bands, Contrast, _base, _verify, band_effects, contextual
from progen3_moe.routing import Mode, overrides
from progen3_moe.scoring import Score, score
from progen3_moe.types import Direction

DONOR = "ACDEFGHIKLMNPQ"
SITE = 6
OBSERVED = DONOR[: SITE - 1] + "W" + DONOR[SITE:]
MODES: tuple[Mode, ...] = get_args(Mode)
DIRECTIONS: tuple[Direction, ...] = ("fwd", "rev")
BANDS = (tuple(range(5)), tuple(range(5, 12)), tuple(range(12, 17)), tuple(range(12)))


@cache
def _model(seed: int) -> ProGen3:
    model = ProGen3(Config(hidden_size=16, intermediate_size=32, layers=17, heads=2)).eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if not name.endswith("norm.weight"):
                param.copy_(0.03 * torch.randn(param.shape, generator=g, dtype=param.dtype))
    return model


def _oracle(c: Contrast, mode: Mode) -> tuple[int | None, int, int]:
    sets = weights = 0
    first: int | None = None
    for route in c.replay.require_output().routes:
        for j in range(route.indices.shape[1]):
            ids = route.indices[0, j].tolist()
            nat = route.native_indices[0, j].tolist()
            if set(ids) != set(nat):
                sets += 1
                effective = True
            else:
                differs = dict(zip(ids, route.weights[0, j].tolist(), strict=True)) != dict(
                    zip(nat, route.native_weights[0, j].tolist(), strict=True)
                )
                weights += differs
                effective = differs and mode == "all_site_donor_weights"
            if effective and (first is None or j < first):
                first = j
    return first, sets, weights


def _counts(c: Contrast) -> tuple[int | None, int, int]:
    return c.first, c.set_changes, c.weight_changes


def _assert_same_score(a: Score, b: Score) -> None:
    assert torch.equal(a.ll, b.ll)
    assert (a.total, a.direct, a.next_target, a.tail) == (b.total, b.direct, b.next_target, b.tail)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("mode", MODES)
def test_counts_and_first_match_brute_force(direction: Direction, mode: Mode) -> None:
    c = contextual(_model(0), DONOR, OBSERVED, SITE, direction, mode=mode, capture=True)
    assert (c.first, c.set_changes, c.weight_changes) == _oracle(c, mode)
    assert c.delta == c.native.total - c.replay.total


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_nonzero_changes_occur(direction: Direction) -> None:
    runs = [
        contextual(_model(s), DONOR, OBSERVED, SITE, direction, mode="all_site_donor_weights") for s in range(4)
    ]
    assert any(c.first is not None and c.set_changes > 0 for c in runs)
    assert any(c.weight_changes > 0 for c in runs)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("mode", MODES)
def test_self_is_exact_identity(direction: Direction, mode: Mode) -> None:
    c = contextual(_model(0), DONOR, DONOR, SITE, direction, mode=mode, capture=True)
    assert (c.first, c.set_changes, c.weight_changes) == (None, 0, 0)
    assert c.delta == 0.0
    assert torch.equal(c.native.ll, c.replay.ll)
    assert torch.equal(c.native.require_output().logits, c.replay.require_output().logits)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("layer", [0, 8, 16])
def test_singleton_layer(direction: Direction, mode: Mode, layer: int) -> None:
    c = contextual(_model(0), DONOR, OBSERVED, SITE, direction, mode=mode, layers=(layer,), capture=True)
    assert (c.first, c.set_changes, c.weight_changes) == _oracle(c, mode)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("mode", MODES)
def test_context_capture(direction: Direction, mode: Mode) -> None:
    models = tuple(map(_model, range(4)))
    lean = [contextual(m, DONOR, OBSERVED, SITE, direction, mode=mode) for m in models]
    traced = [contextual(m, DONOR, OBSERVED, SITE, direction, mode=mode, capture=True) for m in models]
    for a, b in zip(lean, traced, strict=True):
        assert _counts(a) == _counts(b) == _oracle(b, mode)
        assert a.delta == b.delta == b.native.total - b.replay.total
        _assert_same_score(a.native, b.native)
        _assert_same_score(a.replay, b.replay)
        assert a.native.output is None and a.replay.output is None
        assert b.native.output is not None and b.replay.output is not None
    if mode == "all_site_donor_weights":
        assert any(c.first is not None and c.set_changes > 0 for c in traced)
        assert any(c.weight_changes > 0 for c in traced)
        assert any(c.delta != 0.0 for c in traced)
    with pytest.raises(ValueError):
        replace(traced[0], replay=lean[0].replay)
    with pytest.raises(ValueError):
        replace(traced[0], native=lean[0].native)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_band_effects_match_contextual_and_close(direction: Direction) -> None:
    model = _model(0)
    b = band_effects(model, DONOR, OBSERVED, SITE, direction)
    runs = [contextual(model, DONOR, OBSERVED, SITE, direction, layers=band) for band in BANDS]
    full = contextual(model, DONOR, OBSERVED, SITE, direction)
    assert (b.early, b.middle, b.late, b.cumulative) == tuple(r.delta for r in runs)
    assert b.total == full.delta
    d = runs[0].native.total
    assert b.sequential == (
        d - runs[0].replay.total,
        runs[0].replay.total - runs[3].replay.total,
        runs[3].replay.total - full.replay.total,
    )
    assert b.sequential[0] == b.early
    assert b.closure == abs(sum(b.sequential) - b.total)
    assert b.closure < 1e-12


@pytest.mark.parametrize("closure", [-1e-15, 1e-12, 1.0, float("nan")])
def test_closure_rejected(closure: float) -> None:
    with pytest.raises(ValueError, match="closure"):
        Bands(0.0, 0.0, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), closure)


def test_invalid_inputs_rejected() -> None:
    m = _model(0)
    two_sites = OBSERVED[:2] + "W" + OBSERVED[3:]
    with pytest.raises(ValueError):
        contextual(m, DONOR, two_sites, SITE, "fwd")
    with pytest.raises(ValueError):
        band_effects(m, DONOR, two_sites, SITE, "rev")
    for site in (0, len(DONOR) + 1):
        with pytest.raises(ValueError):
            contextual(m, DONOR, DONOR, site, "fwd")
    with pytest.raises(ValueError):
        contextual(m, DONOR, DONOR[:-1], SITE, "fwd")
    with pytest.raises(ValueError):
        contextual(m, "", "", 1, "fwd")
    for layers in ((3, 4), (17,), (5, 6, 7)):
        with pytest.raises(ValueError):
            contextual(m, DONOR, OBSERVED, SITE, "fwd", layers=layers)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("offset", [0, 1])
def test_perturbation_at_and_after_token_rejected(direction: Direction, offset: int) -> None:
    model = _model(0)
    native, donor_routes, token = _base(model, DONOR, DONOR, SITE, direction)
    ov = overrides(donor_routes, exclude=token)
    rep = score(model, DONOR, direction, SITE, replay=ov, capture=True)
    _verify(native, donor_routes, rep, ov, "recompute_softmax", token)
    out = rep.require_output()
    logits = out.logits.clone()
    logits[0, token + offset, 0] += 1.0
    hidden = out.hidden.clone()
    hidden[0, token + offset, 0] += 1.0
    bad_logits = replace(out, logits=logits)
    for bad_output in (bad_logits, replace(out, hidden=hidden)):
        with pytest.raises(ValueError, match="prefix before first"):
            _verify(native, donor_routes, replace(rep, output=bad_output), ov, "recompute_softmax", token)
    if offset == 0:
        with pytest.raises(ValueError, match="through token"):
            _verify(native, donor_routes, replace(rep, output=bad_logits), ov, "recompute_softmax", token)


@pytest.mark.parametrize("direction", DIRECTIONS)
def test_mask_covering_token_rejected(direction: Direction) -> None:
    model = _model(0)
    native, donor_routes, token = _base(model, DONOR, DONOR, SITE, direction)
    ov = overrides(donor_routes, exclude=token)
    rep = score(model, DONOR, direction, SITE, replay=ov, capture=True)
    widened = {k: replace(v, mask=torch.ones_like(v.mask)) for k, v in ov.items()}
    with pytest.raises(ValueError, match="override mask"):
        _verify(native, donor_routes, rep, widened, "recompute_softmax", token)
