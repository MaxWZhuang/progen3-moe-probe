from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from progen3_moe.attribution import fixed_rms, midpoint
from progen3_moe.model import Config, Output, ProGen3

_SEQ = 6
_LAYERS = 2


def _model() -> ProGen3:
    return ProGen3(Config(hidden_size=16, intermediate_size=32, layers=_LAYERS, heads=2))


def _ids(seed: int, batch: int = 1, seq: int = _SEQ) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 20, (batch, seq), generator=gen, dtype=torch.int64)


def _run(model: ProGen3, ids: torch.Tensor) -> Output:
    positions = torch.arange(ids.shape[1], dtype=torch.int64).expand(ids.shape).clone()
    with torch.no_grad():
        result: Output = model(ids, positions, capture=True)
    return result


def _pair() -> tuple[ProGen3, Output, Output, torch.Tensor]:
    model = _model()
    ids_d, ids_c = _ids(1), _ids(2)
    return model, _run(model, ids_d), _run(model, ids_c), ids_d


def test_fixed_rms_replays_logits_and_hidden() -> None:
    model = _model()
    out = _run(model, _ids(1))
    att = fixed_rms(model, out)
    torch.testing.assert_close(att.reconstructed_logits, out.logits, atol=1e-5, rtol=0.0)
    torch.testing.assert_close(att.reconstructed_hidden, out.final, atol=1e-5, rtol=0.0)
    assert att.max_abs_logit_diff < 1e-5
    assert att.max_hidden_state_diff < 1e-5
    assert att.max_rel_logit_diff < 1e-5
    assert tuple(att.embed_logits.shape) == (1, _SEQ, 134)
    assert tuple(att.attn_logits.shape) == (_LAYERS, 1, _SEQ, 134)
    assert tuple(att.expert_logits.shape) == (_LAYERS, 2, 1, _SEQ, 134)


def test_fixed_rms_matches_independent_mixture_oracle() -> None:
    model = _model()
    out = _run(model, _ids(3))
    att = fixed_rms(model, out)
    inv = torch.rsqrt(out.final.pow(2).mean(dim=-1, keepdim=True) + model.config.eps)
    moe = torch.stack(list(out.mixture)).sum(dim=0)
    attn = torch.stack(list(out.attention)).sum(dim=0)
    oracle = ((out.embedding + attn + moe) * inv) * model.model.norm.weight
    oracle_logits = oracle @ model.lm_head.weight.t()
    total = att.embed_logits + att.attn_logits.sum(dim=0) + att.expert_logits.sum(dim=(0, 1))
    torch.testing.assert_close(total, oracle_logits, atol=1e-5, rtol=0.0)


def test_fixed_rms_routed_height_agrees_with_fixed_height() -> None:
    model = _model()
    out = _run(model, _ids(4))
    fixed = fixed_rms(model, out, fixed_bucket_m=True)
    routed = fixed_rms(model, out, fixed_bucket_m=False)
    torch.testing.assert_close(fixed.expert_logits, routed.expert_logits, atol=1e-6, rtol=0.0)


def test_midpoint_identity_replay_is_exactly_zero() -> None:
    model = _model()
    ids = _ids(1)
    out = _run(model, ids)
    mid = midpoint(model, out, out, ids)
    for term in (mid.embedding, mid.attention, mid.experts, mid.normalization, mid.gap, mid.remainder, mid.exact):
        assert torch.count_nonzero(term) == 0
    assert mid.closure == 0.0
    assert mid.identity == 0.0


def test_midpoint_nonzero_difference_closes_on_target_log_ratio() -> None:
    model, d, c, ids = _pair()
    mid = midpoint(model, d, c, ids)
    assert float(mid.exact.abs().max()) > 0.0
    assert float(mid.embedding.abs().max()) > 0.0
    assert mid.closure < 1e-11
    parts = (
        mid.embedding
        + mid.attention.sum(dim=0)
        + mid.experts.sum(dim=(0, 1))
        + mid.normalization
        + mid.gap
        + mid.remainder
    )
    torch.testing.assert_close(parts, mid.exact, atol=1e-11, rtol=0.0)


def test_midpoint_exact_matches_log_softmax_oracle() -> None:
    model, d, c, ids = _pair()
    mid = midpoint(model, d, c, ids)
    lp_d = torch.log_softmax(d.logits.double(), dim=-1)[0, :-1]
    lp_c = torch.log_softmax(c.logits.double(), dim=-1)[0, :-1]
    rows = torch.arange(_SEQ - 1)
    expected = lp_d[rows, ids[0, 1:]] - lp_c[rows, ids[0, 1:]]
    assert torch.equal(mid.exact, expected)


def test_midpoint_shapes_are_unbatched_targets() -> None:
    model, d, c, ids = _pair()
    mid = midpoint(model, d, c, ids)
    n = _SEQ - 1
    assert tuple(mid.embedding.shape) == (n,)
    assert tuple(mid.normalization.shape) == (n,)
    assert tuple(mid.gap.shape) == (n,)
    assert tuple(mid.remainder.shape) == (n,)
    assert tuple(mid.exact.shape) == (n,)
    assert tuple(mid.attention.shape) == (_LAYERS, n)
    assert tuple(mid.experts.shape) == (_LAYERS, 8, n)
    assert mid.embedding.dtype == torch.float64


def test_midpoint_routed_height_closes() -> None:
    model, d, c, ids = _pair()
    mid = midpoint(model, d, c, ids, fixed_bucket_m=False)
    assert mid.closure < 1e-11


def test_corrupted_attention_write_breaks_conservation() -> None:
    model = _model()
    out = _run(model, _ids(1))
    attention = (out.attention[0] + 1e-3, *out.attention[1:])
    with pytest.raises(ValueError, match="replay violated"):
        fixed_rms(model, replace(out, attention=attention))


def test_corrupted_expert_input_breaks_conservation() -> None:
    model = _model()
    out = _run(model, _ids(1))
    normalized = (out.normalized[0] * 50.0 + 1.0, *out.normalized[1:])
    with pytest.raises(ValueError, match="replay violated"):
        fixed_rms(model, replace(out, normalized=normalized))


def test_corrupted_route_weight_breaks_conservation() -> None:
    model = _model()
    out = _run(model, _ids(1))
    route = out.routes[0]
    routes = (replace(route, weights=route.weights * 0.5), *out.routes[1:])
    with pytest.raises(ValueError, match="replay violated"):
        fixed_rms(model, replace(out, routes=routes))


def test_midpoint_rejects_corrupted_side() -> None:
    model, d, c, ids = _pair()
    attention = (c.attention[0] + 1e-3, *c.attention[1:])
    with pytest.raises(ValueError, match="replay violated"):
        midpoint(model, d, replace(c, attention=attention), ids)


def test_hidden_state_limit_is_strict() -> None:
    model = _model()
    out = _run(model, _ids(1))
    with pytest.raises(ValueError, match="replay violated"):
        fixed_rms(model, replace(out, final=out.final + 2e-5))


def test_logit_limit_is_strict() -> None:
    model = _model()
    out = _run(model, _ids(1))
    fixed_rms(model, replace(out, logits=out.logits + 5e-6))
    with pytest.raises(ValueError, match="replay violated"):
        fixed_rms(model, replace(out, logits=out.logits + 2e-5))


def test_padded_or_unequal_shapes_are_rejected() -> None:
    model = _model()
    out = _run(model, _ids(1))
    short = (out.attention[0][:, :-1], *out.attention[1:])
    with pytest.raises(ValueError, match="padded or incomplete"):
        fixed_rms(model, replace(out, attention=short))
    with pytest.raises(ValueError, match="padded or incomplete"):
        fixed_rms(model, replace(out, logits=out.logits[:, :-1]))
    other = _run(model, _ids(2, seq=_SEQ + 1))
    with pytest.raises(ValueError, match="equal shapes"):
        midpoint(model, out, other, _ids(1))


def test_incomplete_layer_trace_is_rejected() -> None:
    model = _model()
    out = _run(model, _ids(1))
    with pytest.raises(ValueError, match="every layer"):
        fixed_rms(
            model,
            replace(
                out,
                routes=out.routes[:1],
                attention=out.attention[:1],
                mixture=out.mixture[:1],
                normalized=out.normalized[:1],
                pre_downcast=out.pre_downcast[:1],
            ),
        )


def test_midpoint_rejects_batches_and_bad_ids() -> None:
    model, d, c, ids = _pair()
    with pytest.raises(ValueError, match="ids must be int64"):
        midpoint(model, d, c, ids[:, :-1])
    with pytest.raises(ValueError, match="vocabulary"):
        midpoint(model, d, c, ids + 1000)
    batched = _run(model, _ids(5, batch=2))
    with pytest.raises(ValueError, match="one sequence"):
        midpoint(model, batched, batched, _ids(5, batch=2))
