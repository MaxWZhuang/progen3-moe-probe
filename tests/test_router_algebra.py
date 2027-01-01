from __future__ import annotations

import math
from typing import cast

import pytest
import torch
import torch.nn.functional as F

from progen3_moe.routing import (
    LearnedRouter,
    Mode,
    Override,
    Route,
    cached,
    change_one,
    overrides,
)

ROW = [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]


def _identity_router() -> LearnedRouter:
    router = LearnedRouter(8)
    with torch.no_grad():
        router.layer.weight.copy_(torch.eye(8))
    return router


def _routes(n: int, dtype: torch.dtype = torch.float32) -> list[Route]:
    idx = torch.tensor([0, 1]).expand(2, 6, 2).clone()
    w = torch.tensor([0.75, 0.25], dtype=dtype).expand(2, 6, 2).clone()
    m = torch.zeros(2, 6)
    return [Route(idx.clone(), w.clone(), m.clone(), m.clone(), idx.clone(), w.clone()) for _ in range(n)]


def test_native_matches_explicit_ops() -> None:
    x = torch.tensor([ROW, ROW[::-1]])
    route = _identity_router()(x)
    probs = F.linear(x, torch.eye(8)).softmax(dim=-1)
    top, idx = torch.topk(probs, 2, dim=-1)
    assert torch.equal(route.indices, idx)
    assert torch.equal(route.weights, top / top.sum(dim=-1, keepdim=True))
    assert torch.equal(route.native_indices, route.indices)
    assert torch.equal(route.native_weights, route.weights)
    assert torch.equal(route.logit_margin, torch.tensor([1.0, 1.0]))
    p3 = torch.topk(probs, 3, dim=-1).values
    assert torch.equal(route.prob_margin, p3[:, 1] - p3[:, 2])
    expected = 1.0 / (1.0 + math.exp(-1.0))
    torch.testing.assert_close(route.weights[0, 0].double(), torch.tensor(expected, dtype=torch.float64), rtol=1e-6, atol=0)


def test_pre_uses_fp32_gate_and_casts_weights() -> None:
    x32 = torch.tensor([ROW])
    route = _identity_router()(x32.to(torch.bfloat16), pre_downcast=x32)
    assert route.weights.dtype == torch.bfloat16
    assert route.logit_margin.dtype == torch.float32
    assert torch.equal(route.logit_margin, torch.tensor([1.0]))


def test_ties_keep_exact_zero_margins() -> None:
    x = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    route = _identity_router()(x)
    assert route.logit_margin.item() == 0.0
    assert route.prob_margin.item() == 0.0
    assert set(route.indices[0].tolist()) <= {0, 1, 2}
    assert abs(route.weights.sum().item() - 1.0) < 1e-6


def test_recompute_underflow_falls_back_to_gated_softmax() -> None:
    x = torch.tensor([[10.0, 9.0, 0.0, 0.0, 0.0, 0.0, -300.0, -310.0]])
    ov = Override(torch.tensor([[6, 7]]), torch.tensor([True]))
    route = _identity_router()(x, override=ov)
    assert torch.isfinite(route.weights).all()
    expected = torch.tensor([1.0 / (1.0 + math.exp(-10.0)), math.exp(-10.0) / (1.0 + math.exp(-10.0))], dtype=torch.float64)
    torch.testing.assert_close(route.weights[0].double(), expected, rtol=1e-6, atol=1e-7)
    assert route.indices[0].tolist() == [6, 7]
    assert route.native_indices[0].tolist() == [0, 1]


def test_recompute_renormalizes_forced_probabilities() -> None:
    x = torch.tensor([ROW, ROW])
    ov = Override(torch.tensor([[2, 3], [2, 3]]), torch.tensor([False, True]))
    route = _identity_router()(x, override=ov)
    assert torch.equal(route.weights[0], route.native_weights[0])
    assert route.indices[0].tolist() == [0, 1]
    expected = math.e / (math.e + 1.0)
    assert abs(route.weights[1, 0].item() - expected) < 1e-6


def test_swapped_set_and_donor_weights() -> None:
    x = torch.tensor([ROW, ROW])
    forced = torch.tensor([[1, 0], [2, 3]])
    donor = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    mask = torch.tensor([True, True])
    router = _identity_router()
    flipped: Mode = "flipped_only_donor_weights"
    everywhere: Mode = "all_site_donor_weights"
    only = router(x, override=Override(forced, mask, flipped, donor))
    assert only.indices.tolist() == [[0, 1], [2, 3]]
    assert torch.equal(only.weights[0], only.native_weights[0])
    assert torch.equal(only.weights[1], donor[1])
    full = router(x, override=Override(forced, mask, everywhere, donor))
    assert full.indices.tolist() == [[1, 0], [2, 3]]
    assert torch.equal(full.weights, donor)
    assert torch.equal(full.native_weights, only.native_weights)
    assert full.native_indices.tolist() == [[0, 1], [0, 1]]


def test_forward_and_override_shape_failures() -> None:
    router = _identity_router()
    with pytest.raises(ValueError):
        router(torch.zeros(3, 7))
    with pytest.raises(ValueError):
        router(torch.zeros(3, 8), pre_downcast=torch.zeros(2, 8))
    with pytest.raises(ValueError):
        router(torch.zeros(3, 8), override=Override(torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, dtype=torch.bool)))
    with pytest.raises(ValueError):
        Override(torch.zeros(2, 2, dtype=torch.int32), torch.zeros(2, dtype=torch.bool))
    with pytest.raises(ValueError):
        Override(torch.zeros(2, 2, dtype=torch.int64), torch.zeros(3, dtype=torch.bool))
    with pytest.raises(ValueError):
        Override(torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, dtype=torch.bool), "all_site_donor_weights")
    with pytest.raises(ValueError):
        Override(torch.zeros(2, 2, dtype=torch.int64), torch.zeros(2, dtype=torch.bool), cast(Mode, "other"))
    r = _routes(1)[0]
    with pytest.raises(ValueError):
        Route(r.indices, r.weights[:, :, :1], r.logit_margin, r.prob_margin, r.native_indices, r.native_weights)


def test_exclusion_prefix_and_layer_masks() -> None:
    routes = _routes(17)
    everything = overrides(routes)
    assert sorted(everything) == list(range(17))
    assert bool(everything[3].mask.all())
    context = overrides(routes, exclude=2)[0].mask
    assert context.shape == (2, 6)
    assert context[:, 2].eq(False).all() and context[:, [0, 1, 3, 4, 5]].all()
    prefix = overrides(routes, pin=3)[0].mask
    assert prefix[:, :3].all() and not prefix[:, 3:].any()
    assert not overrides(routes, pin=0)[0].mask.any()
    with pytest.raises(ValueError):
        overrides(routes, exclude=1, pin=2)
    with pytest.raises(ValueError):
        overrides(routes, exclude=6)
    with pytest.raises(ValueError):
        overrides(routes, pin=7)
    for block in (range(5), range(5, 12), range(12, 17)):
        assert sorted(overrides(routes, layers=list(block))) == list(block)
    with pytest.raises(ValueError):
        overrides(routes, layers=[0, 1])
    with pytest.raises(ValueError):
        overrides(routes[:5], layers=list(range(5, 12)))
    donor = overrides(routes, mode="all_site_donor_weights", layers=list(range(5)))[0]
    assert donor.weights is not None and donor.mode == "all_site_donor_weights"
    assert overrides(routes)[0].weights is None


def test_donor_corruption_fails() -> None:
    def corrupted(idx: torch.Tensor | None = None, w: torch.Tensor | None = None, dtype: torch.dtype = torch.float32) -> list[Route]:
        r = _routes(1, dtype)[0]
        return [Route(idx if idx is not None else r.indices, w if w is not None else r.weights,
                      r.logit_margin, r.prob_margin, r.native_indices, r.native_weights)]

    base = _routes(1)[0]
    bad_ids = base.indices.clone()
    bad_ids[0, 0, 1] = 8
    same_ids = base.indices.clone()
    same_ids[1, 2, 1] = same_ids[1, 2, 0]
    negative = base.weights.clone()
    negative[0, 0] = torch.tensor([1.25, -0.25])
    off_sum = base.weights.clone()
    off_sum[0, 0, 0] = 0.76
    for routes in (corrupted(idx=bad_ids), corrupted(idx=same_ids), corrupted(w=negative), corrupted(w=off_sum)):
        with pytest.raises(ValueError):
            overrides(routes, layers=None)
    low = _routes(1, torch.bfloat16)[0]
    low_w = low.weights.clone()
    low_w[0, 0, 0] = 0.76
    overrides([Route(low.indices, low_w, low.logit_margin, low.prob_margin, low.native_indices, low.native_weights)])


def _with_weights(r: Route, w: torch.Tensor, low: bool) -> Route:
    return Route(r.indices, w, r.logit_margin, r.prob_margin, r.native_indices, r.native_weights, low)


def test_low_precision_flag_sets_tolerance() -> None:
    base = _routes(1)[0]
    w = torch.tensor([0.5, 0.50390625]).expand(2, 6, 2).clone()
    overrides([_with_weights(base, w, True)])
    with pytest.raises(ValueError):
        overrides([_with_weights(base, w, False)])
    bad = torch.tensor([0.5, 0.55]).expand(2, 6, 2).clone()
    with pytest.raises(ValueError):
        overrides([_with_weights(base, bad, True)])


def test_forward_propagates_low_precision() -> None:
    x = torch.tensor([ROW])
    router = _identity_router()
    assert not router(x).low_precision
    assert router(x.to(torch.bfloat16), pre_downcast=x).low_precision
    ov = Override(torch.tensor([[0, 1]]), torch.tensor([True]))
    assert router(x.to(torch.bfloat16), pre_downcast=x, override=ov).low_precision
    assert not router(x, override=ov).low_precision


def test_pre_and_route_validation() -> None:
    router = _identity_router()
    x = torch.tensor([ROW])
    with pytest.raises(ValueError):
        router(x, pre_downcast=x.double())
    r = _routes(1)[0]
    with pytest.raises(ValueError):
        Route(r.indices[:0], r.weights[:0], r.logit_margin[:0], r.prob_margin[:0], r.native_indices[:0], r.native_weights[:0])
    with pytest.raises(ValueError):
        overrides([])
    short = _routes(1)[0]
    short = Route(short.indices[:, :3], short.weights[:, :3], short.logit_margin[:, :3], short.prob_margin[:, :3],
                  short.native_indices[:, :3], short.native_weights[:, :3])
    with pytest.raises(ValueError):
        overrides([r, short])


def test_cumulative_and_single_layer_patches() -> None:
    routes = _routes(17)
    assert sorted(overrides(routes, layers=list(range(12)))) == list(range(12))
    assert sorted(overrides(routes, layers=[7])) == [7]
    assert sorted(overrides(routes, layers=[16])) == [16]
    for bad in ([], [17], [-1], [3, 3], [0, 1, 2], [4, 3, 2, 1, 0], list(range(11)), list(range(13))):
        with pytest.raises(ValueError):
            overrides(routes, layers=bad)
    with pytest.raises(ValueError):
        overrides(routes[:12], layers=[12])
    assert sorted(overrides(routes[:12], layers=list(range(12)))) == list(range(12))


def test_synthetic_cached_requirements() -> None:
    a = torch.zeros(2, 8)
    with pytest.raises(ValueError):
        cached(_identity_router(), torch.zeros(2, 7), torch.zeros(2, 7), synthetic=True)
    with pytest.raises(ValueError):
        cached(LearnedRouter(8, dtype=torch.bfloat16), a, a.clone(), synthetic=True)
    assert cached(_identity_router(), a, a.clone(), synthetic=True).cells["A/G_F"].weights.dtype == torch.float32


def test_override_is_isolated_from_donor() -> None:
    routes = _routes(1)
    ov = overrides(routes, mode="all_site_donor_weights")[0]
    assert ov.indices.data_ptr() != routes[0].indices.data_ptr()
    assert ov.weights is not None and ov.weights.data_ptr() != routes[0].weights.data_ptr()
    routes[0].indices[0, 0, 0] = 7
    routes[0].weights[0, 0, 0] = 0.0
    assert ov.indices[0, 0, 0].item() == 0
    assert ov.weights[0, 0, 0].item() == 0.75


def test_change_one_picks_best_excluded_with_low_id_ties() -> None:
    indices = torch.tensor([[[0, 1]] * 3] * 2)
    logits = torch.zeros(2, 3, 8)
    logits[1, 2] = torch.tensor([5.0, 4.0, 1.0, 3.0, 3.0, 0.0, -1.0, 2.0])
    before = indices.clone()
    out = change_one(indices, logits, 1, 2)
    assert out[1, 2].tolist() == [0, 3]
    assert torch.equal(indices, before)
    expected = before.clone()
    expected[1, 2, 1] = 3
    assert torch.equal(out, expected)
    logits[0, 0] = torch.tensor([9.0, 9.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert change_one(indices, logits, 0, 0)[0, 0].tolist() == [0, 2]
    logits[0, 1, 3] = float("nan")
    with pytest.raises(ValueError):
        change_one(indices, logits, 0, 1)
    with pytest.raises(ValueError):
        change_one(indices, logits, 0, 3)


def test_cached_structure_and_closed_form_values() -> None:
    router = _identity_router()
    a = torch.tensor([ROW, ROW[::-1]])
    d = a.flip(-1)
    out = cached(router, a, d, synthetic=True)
    assert len(out.cells) == 6
    assert list(out.transitions) == [
        "A/G_F->A/G_Bq",
        "A/G_F->A/G_Fq",
        "A/G_Fq->A/G_Bq",
        "A/G_F->D/G_F",
        "A/G_F->D/G_Fq",
        "A/G_F->D/G_Bq",
        "D/G_F->D/G_Bq",
    ]
    assert list(out.interaction) == ["G_Fq", "G_F"]
    assert not out.transitions["A/G_F->A/G_Bq"].flip.any()
    assert out.transitions["A/G_F->A/G_Bq"].l1.abs().max().item() == 0.0
    step = out.transitions["A/G_F->D/G_F"]
    assert step.flip.tolist() == [True, True]
    s = 1.0 / (1.0 + math.exp(-1.0))
    torch.testing.assert_close(step.l1.double(), torch.full((2,), 2.0, dtype=torch.float64), rtol=0, atol=1e-6)
    expected_l2 = math.sqrt(2.0 * (s * s + (1.0 - s) ** 2))
    torch.testing.assert_close(step.l2.double(), torch.full((2,), expected_l2, dtype=torch.float64), rtol=0, atol=1e-6)
    total = out.transitions["A/G_F->D/G_Bq"].flip.long()
    local = out.transitions["A/G_F->A/G_Bq"].flip.long()
    assert torch.equal(out.interaction["G_F"], total - local - step.flip.long())
    assert out.interaction["G_F"].dtype == torch.int64
    assert not out.interaction["G_Fq"].any()


def test_cached_matches_explicit_gate_on_random_states() -> None:
    gen = torch.Generator().manual_seed(0)
    router = LearnedRouter(16)
    with torch.no_grad():
        router.layer.weight.copy_(torch.randn(8, 16, generator=gen))
    a, d = torch.randn(32, 16, generator=gen), torch.randn(32, 16, generator=gen)
    out = cached(router, a, d, synthetic=True)
    top_a = torch.topk(F.linear(a, router.layer.weight).softmax(dim=-1), 2, dim=-1).indices
    top_d = torch.topk(F.linear(d, router.layer.weight).softmax(dim=-1), 2, dim=-1).indices
    expected = top_a.sort(dim=-1).values.ne(top_d.sort(dim=-1).values).any(dim=-1)
    assert expected.any()
    assert torch.equal(out.transitions["A/G_F->D/G_F"].flip, expected)


def test_cached_refuses_cpu_without_synthetic_flag() -> None:
    router = _identity_router()
    a = torch.zeros(2, 8)
    with pytest.raises(RuntimeError, match="pending_hardware_verification"):
        cached(router, a, a.clone())
    with pytest.raises(ValueError):
        cached(router, a.to(torch.bfloat16), a.to(torch.bfloat16), synthetic=True)
    with pytest.raises(ValueError):
        cached(router, a, torch.zeros(3, 8), synthetic=True)
