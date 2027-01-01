from __future__ import annotations

import copy
import weakref
from dataclasses import replace
from typing import cast

import pytest
import torch

from progen3_moe.diagnostics import Control, Paths, precision_paths, prefix_control
from progen3_moe.model import Config, Output, ProGen3
from progen3_moe.scoring import Score, score
from progen3_moe.types import ARM_ORDER, Arm, Direction

_SEQUENCE = "ACDEFGHIKLMN"
_SITE = 5
_LAYERS = 2
_COORDS = ((0, 3), (1, 4))


def _model(seed: int, layers: int = _LAYERS, heads: int = 2) -> ProGen3:
    config = Config(hidden_size=16, intermediate_size=32, layers=layers, heads=heads)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return ProGen3(config, dtype=torch.float32, device="cpu")


def _perturbed(base: ProGen3, scale: float) -> ProGen3:
    donor = copy.deepcopy(base)
    weight = donor.model.embed_tokens.weight
    noise = torch.randn(weight.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        weight.add_(scale * noise)
    return donor


def _perturbed_paths(direction: Direction, *, capture: bool) -> Paths:
    base = _model(1)
    donor = _perturbed(base, 0.01)
    return precision_paths(base, donor, _SEQUENCE, direction, synthetic=True, capture=capture)


def _assert_same_score(a: Score, b: Score) -> None:
    assert torch.equal(a.ll, b.ll)
    assert (a.total, a.direct, a.next_target, a.tail) == (b.total, b.direct, b.next_target, b.tail)


def _layer0_support(paths: Paths) -> torch.Tensor:
    e = paths.scores[4].require_output().routes[0].indices[0]
    p = paths.scores[5].require_output().routes[0].indices[0]
    return (e.sort(dim=-1).values == p.sort(dim=-1).values).all(dim=-1)


@pytest.mark.parametrize("direction", ["fwd", "rev"])
def test_self_paths_are_identical_and_anchored(direction: Direction) -> None:
    paths = precision_paths(_model(0), _model(0), _SEQUENCE, direction, synthetic=True)
    assert paths.synthetic and len(paths.scores) == 8
    assert paths.anchors == (_LAYERS, _LAYERS, 1)
    for s in paths.scores[1:]:
        assert torch.equal(s.ll, paths.scores[0].ll)


@pytest.mark.parametrize("direction", ["fwd", "rev"])
def test_perturbed_donor_changes_paths_but_keeps_anchors(direction: Direction) -> None:
    paths = _perturbed_paths(direction, capture=True)
    support = _layer0_support(paths)
    assert 0 < int(support.sum()) < support.numel()
    assert not torch.equal(paths.scores[0].ll, paths.scores[3].ll)
    assert paths.anchors == (_LAYERS, _LAYERS, 1)


def test_scores_by_arm() -> None:
    a = _model(1)
    paths = precision_paths(a, _perturbed(a, 0.01), _SEQUENCE, "fwd", synthetic=True)
    names: tuple[Arm, ...] = (
        "A_32", "B_num", "C_num", "D_16", "E_fix", "C_num_fp32w", "C_num_donorW", "B_num_donorW"
    )
    got = tuple(paths.for_arm(name) for name in names)
    assert ARM_ORDER == names
    assert len({id(s) for s in got}) == len(names)
    assert all(g is s for g, s in zip(got, paths.scores, strict=True))
    with pytest.raises(ValueError, match="not in tuple"):
        paths.for_arm(cast(Arm, "C_num_donorw"))


@pytest.mark.parametrize("direction", ["fwd", "rev"])
def test_paths_capture(direction: Direction) -> None:
    lean = _perturbed_paths(direction, capture=False)
    traced = _perturbed_paths(direction, capture=True)
    assert lean.anchors == traced.anchors == (_LAYERS, _LAYERS, 1)
    assert lean.synthetic and traced.synthetic
    for a, b in zip(lean.scores, traced.scores, strict=True):
        _assert_same_score(a, b)
    assert sum(s.output is not None for s in lean.scores) == 0
    assert sum(s.output is not None for s in traced.scores) == len(ARM_ORDER)
    assert lean.cells is None
    assert traced.cells is not None and len(traced.cells) == _LAYERS
    assert all(len(c.cells) == 6 for c in traced.cells)


def test_paths_reject_inconsistent_capture() -> None:
    lean = _perturbed_paths("fwd", capture=False)
    traced = _perturbed_paths("fwd", capture=True)
    with pytest.raises(ValueError, match="captured or all be lean"):
        replace(traced, scores=(lean.scores[0], *traced.scores[1:]))
    with pytest.raises(ValueError, match="captured or all be lean"):
        replace(lean, scores=(traced.scores[0], *lean.scores[1:]))
    with pytest.raises(ValueError, match="captured or all be lean"):
        replace(lean, cells=traced.cells)
    with pytest.raises(ValueError, match="one cached cell per layer"):
        replace(traced, cells=())
    for anchors in ((_LAYERS, _LAYERS - 1, 1), (_LAYERS, _LAYERS, 0)):
        with pytest.raises(ValueError, match="anchor counts"):
            replace(traced, anchors=anchors)


@pytest.mark.parametrize("direction", ["fwd", "rev"])
def test_large_perturbation_has_no_layer0_alignment_support(direction: Direction) -> None:
    a = _model(1)
    with pytest.raises(ValueError, match="layer-0 weight alignment"):
        precision_paths(a, _perturbed(a, 1.0), _SEQUENCE, direction, synthetic=True)


def test_hardware_and_configuration_guards() -> None:
    with pytest.raises(RuntimeError, match="pending_hardware_verification"):
        precision_paths(_model(0), _model(0), _SEQUENCE, "fwd")
    with pytest.raises(ValueError, match="configuration"):
        precision_paths(_model(0), _model(0, layers=1), _SEQUENCE, "fwd", synthetic=True)
    with pytest.raises(ValueError, match="configuration"):
        precision_paths(_model(0), _model(0, heads=4), _SEQUENCE, "fwd", synthetic=True)


@pytest.mark.parametrize("direction", ["fwd", "rev"])
def test_prefix_control_self_reference(direction: Direction) -> None:
    model = _model(2)
    reference = score(model, _SEQUENCE, direction, _SITE, capture=True)
    control = prefix_control(model, _SEQUENCE, direction, _SITE, reference, coordinates=_COORDS)
    assert (control.layer, control.slot) in _COORDS
    assert control.change > 0.0
    assert control.first is None
    assert torch.equal(control.pinned.ll, control.full.ll)


def test_prefix_control_is_deterministic() -> None:
    model = _model(3)
    reference = score(model, _SEQUENCE, "fwd", _SITE, capture=True)
    first = prefix_control(model, _SEQUENCE, "fwd", _SITE, reference, coordinates=_COORDS)
    second = prefix_control(model, _SEQUENCE, "fwd", _SITE, reference, coordinates=_COORDS)
    assert (first.layer, first.slot, first.change) == (second.layer, second.slot, second.change)


@pytest.mark.parametrize("direction", ["fwd", "rev"])
def test_control_capture(direction: Direction) -> None:
    model = _model(2)
    reference = score(model, _SEQUENCE, direction, _SITE, capture=True)
    lean = prefix_control(model, _SEQUENCE, direction, _SITE, reference, coordinates=_COORDS)
    traced = prefix_control(
        model, _SEQUENCE, direction, _SITE, reference, coordinates=_COORDS, capture=True
    )
    assert (lean.first, lean.layer, lean.slot) == (traced.first, traced.layer, traced.slot)
    assert lean.change == traced.change > 0.0
    _assert_same_score(lean.pinned, traced.pinned)
    _assert_same_score(lean.full, traced.full)
    assert lean.pinned.output is None and lean.full.output is None
    assert traced.pinned.output is not None and traced.full.output is not None
    with pytest.raises(ValueError):
        replace(traced, pinned=lean.pinned)
    with pytest.raises(ValueError):
        replace(traced, full=lean.full)


def test_prefix_needs_reference_capture() -> None:
    model = _model(2)
    lean = score(model, _SEQUENCE, "fwd", _SITE)
    with pytest.raises(ValueError, match="capture=True"):
        prefix_control(model, _SEQUENCE, "fwd", _SITE, lean, coordinates=_COORDS)
    with pytest.raises(ValueError, match="capture=True"):
        prefix_control(model, _SEQUENCE, "fwd", _SITE, lean, coordinates=_COORDS, capture=True)


@pytest.mark.parametrize("coords", [(), ((_LAYERS, 1),), ((0, 99),), ((0, -1),)])
def test_invalid_coordinates_fail(coords: tuple[tuple[int, int], ...]) -> None:
    model = _model(2)
    reference = score(model, _SEQUENCE, "fwd", _SITE, capture=True)
    with pytest.raises(ValueError, match="coordinates"):
        prefix_control(model, _SEQUENCE, "fwd", _SITE, reference, coordinates=coords)


def test_value_objects_validate() -> None:
    model = _model(2)
    s = score(model, _SEQUENCE, "fwd", _SITE)
    with pytest.raises(ValueError):
        Paths((s,), (), (0, 0, 1), True)
    with pytest.raises(ValueError):
        Control(s, s, None, 0, 0, 0.0)


def _hooked_paths(*, capture: bool) -> tuple[Paths, list[int], int]:
    """Self-paired paths, live trace counts as each forward returns and traces still live afterwards."""
    model = _model(0)
    refs: list[weakref.ReferenceType[torch.Tensor]] = []
    live: list[int] = []

    def hook(_module: torch.nn.Module, _args: tuple[object, ...], out: Output) -> None:
        refs.append(weakref.ref(out.pre_downcast[0]))
        live.append(sum(r() is not None for r in refs))

    handle = model.register_forward_hook(hook)
    try:
        paths = precision_paths(model, model, _SEQUENCE, "fwd", synthetic=True, capture=capture)
        remaining = sum(r() is not None for r in refs)
    finally:
        handle.remove()
    return paths, live, remaining


def test_precision_releases_replay_activations() -> None:
    lean, lean_live, lean_after = _hooked_paths(capture=False)
    traced, traced_live, traced_after = _hooked_paths(capture=True)
    arms = len(ARM_ORDER)
    assert len(lean_live) == len(traced_live) == arms
    assert max(lean_live) < arms
    assert lean_after == 0
    assert max(traced_live) == traced_after == arms
    assert all(torch.equal(a.ll, b.ll) for a, b in zip(lean.scores, traced.scores, strict=True))
