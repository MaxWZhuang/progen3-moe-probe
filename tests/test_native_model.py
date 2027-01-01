from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from unittest import mock

import pytest
import torch

from progen3_moe.artifacts import FilePin, ModelPins
from progen3_moe.model import (
    Config,
    Logits,
    Output,
    ProGen3,
    _expand,
    _Step,
    load_model,
    precision_controls,
    precision_scope,
)
from progen3_moe.routing import Mode, Override, overrides

_TINY = Config(hidden_size=16, intermediate_size=24, layers=2, heads=2)
_REVISION = "21a54f71fbdec67fbb7021993831c070db93a381"
_WEIGHTS_SHA = "10aa34ce04ce8ef4da0c82ef05c6ba3e41d0b06c3e493fe712173581e1237b88"


def _model() -> ProGen3:
    return ProGen3(_TINY).eval()


def _inputs(batch: int = 2, seq: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 134, (batch, seq), generator=gen, dtype=torch.int64)
    positions = torch.arange(seq, dtype=torch.int64).expand(batch, seq).contiguous()
    return ids, positions


def _pins() -> ModelPins:
    return ModelPins(
        repo="Profluent-Bio/progen3-339m",
        revision=_REVISION,
        storage_dtype="torch.bfloat16",
        parameters=339245568,
        tensors=175,
        files=(
            FilePin("config.json", 1251, "474cec66e13283f7190da5a6800e5dcd2eee0bfc6d358aed40fea423fe729bab"),
            FilePin("generation_config.json", 132, "d364e7a98f3682768bb8d8355259770ef5faac38bc2b439e55ec519fa35dcfed"),
            FilePin("model.safetensors", 678511536, _WEIGHTS_SHA),
        ),
    )


def _replay(out: Output, mode: Mode, valid: torch.Tensor) -> dict[int, Override]:
    return {
        layer: Override(indices=route.indices, mask=valid.clone(), mode=mode, weights=route.weights)
        for layer, route in enumerate(out.routes)
    }


def test_state_schema_on_meta() -> None:
    model = ProGen3(Config(), dtype=torch.bfloat16, device="meta")
    state = model.state_dict()
    assert len(state) == 175
    assert sum(t.numel() for t in state.values()) == 339245568
    assert all(t.device.type == "meta" for t in state.values())
    assert state["lm_head.weight"].shape == (134, 512)
    assert state["mlm_head.weight"].shape == (134, 512)
    assert state["model.embed_seq_id.weight"].shape == (512, 512)
    assert state["model.norm.weight"].shape == (512,)
    assert state["model.layers.16.block_sparse_moe.router.layer.weight"].shape == (8, 512)
    for name in ("w1", "v1", "w2"):
        assert state[f"model.layers.0.block_sparse_moe.experts.mlp.{name}"].shape == (8 * 1536, 512)
    assert len(list(model.model.layers)) == 17
    assert model.config == Config()


def test_initialization_is_deterministic_and_leaves_global_rng() -> None:
    before = torch.get_rng_state()
    first, second = _model(), _model()
    assert torch.equal(before, torch.get_rng_state())
    for (name, a), (_, b) in zip(first.named_parameters(), second.named_parameters(), strict=True):
        assert torch.equal(a, b), name
        assert torch.isfinite(a).all(), name
        if name.endswith("norm.weight"):
            assert torch.equal(a, torch.ones_like(a)), name


def test_shapes_and_dtypes() -> None:
    out = _model()(*_inputs(), capture=True)
    assert out.logits.shape == (2, 6, 134) and out.logits.dtype == torch.float32
    assert out.hidden.shape == out.embedding.shape == out.final.shape == (2, 6, 16)
    assert len(out.routes) == len(out.attention) == len(out.mixture) == len(out.normalized) == 2
    assert len(out.pre_downcast) == 2
    for route in out.routes:
        assert route.indices.shape == (2, 6, 2) and route.indices.dtype == torch.int64
        assert route.weights.dtype == route.native_weights.dtype == torch.float32
        assert route.logit_margin.shape == route.prob_margin.shape == (2, 6)
        assert route.logit_margin.dtype == route.prob_margin.dtype == torch.float32
        assert not route.low_precision
    for state, wide in zip(out.normalized, out.pre_downcast, strict=True):
        assert state.shape == wide.shape == (2, 6, 16)
        assert wide.dtype == torch.float32
        assert torch.equal(state, wide)


def test_prefix_is_unchanged_by_suffix_perturbation() -> None:
    model = _model()
    ids, positions = _inputs(batch=1, seq=6)
    other = ids.clone()
    other[:, 4:] = (other[:, 4:] + 17) % 134
    base = model(ids, positions, capture=True)
    changed = model(other, positions, capture=True)
    assert torch.equal(base.logits[:, :4], changed.logits[:, :4])
    assert not torch.equal(base.logits[:, 4:], changed.logits[:, 4:])
    for a, b in zip(base.routes, changed.routes, strict=True):
        assert torch.equal(a.indices[:, :4], b.indices[:, :4])


def test_layer_trace_arithmetic() -> None:
    model = _model()
    out = model(*_inputs(), capture=True)
    x = out.embedding
    for layer in range(2):
        x = x + out.attention[layer]
        x = x + out.mixture[layer]
    assert torch.equal(x, out.final)

    mid = out.embedding + out.attention[0]
    wide = mid.double()
    weight = model.state_dict()["model.layers.0.post_attention_layernorm.weight"].double()
    ref = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + _TINY.eps) * weight
    assert (out.pre_downcast[0].double() - ref).abs().max() < 1e-5

    last = out.final.double()
    final_ref = last * torch.rsqrt(last.pow(2).mean(-1, keepdim=True) + _TINY.eps) * model.model.norm.weight.double()
    assert (out.hidden.double() - final_ref).abs().max() < 1e-5
    logits_ref = out.hidden.double() @ model.lm_head.weight.double().t()
    assert (out.logits.double() - logits_ref).abs().max() < 5e-5


def test_expert_matches_closed_form() -> None:
    model = _model()
    state = model.state_dict()
    x = torch.randn(5, 16, generator=torch.Generator().manual_seed(3))
    for e in range(8):
        w1, v1, w2 = (
            state[f"model.layers.1.block_sparse_moe.experts.mlp.{n}"].double().view(8, 24, 16)[e]
            for n in ("w1", "v1", "w2")
        )
        xd = x.double()
        ref = (torch.nn.functional.silu(xd @ w1.t()) * (xd @ v1.t())) @ w2
        assert (model.expert(1, e, x).double() - ref).abs().max() < 1e-5


@pytest.mark.parametrize("fixed", [True, False])
def test_mixture_matches_weighted_expert_sum(fixed: bool) -> None:
    model = _model()
    out = model(*_inputs(), fixed_bucket_m=fixed, capture=True)
    for layer in range(2):
        rows = out.normalized[layer].reshape(-1, 16)
        route = out.routes[layer]
        gate = torch.zeros(rows.shape[0], 8, dtype=torch.float64).scatter_add(
            1, route.indices.reshape(-1, 2), route.weights.reshape(-1, 2).double()
        )
        ref = sum(gate[:, e : e + 1] * model.expert(layer, e, rows).double() for e in range(8))
        assert (out.mixture[layer].reshape(-1, 16).double() - ref).abs().max() < 1e-5


def test_fixed_and_dynamic_agree() -> None:
    model = _model()
    inputs = _inputs()
    fixed = model(*inputs, fixed_bucket_m=True, capture=True)
    dynamic = model(*inputs, fixed_bucket_m=False, capture=True)
    for a, b in zip(fixed.routes, dynamic.routes, strict=True):
        assert torch.equal(a.indices, b.indices)
    assert (fixed.logits - dynamic.logits).abs().max() < 5e-5


def test_fp32_router_matches_native_on_fp32_storage() -> None:
    model = _model()
    inputs = _inputs()
    base, gated = model(*inputs), model(*inputs, fp32_router=True)
    assert torch.equal(base.logits, gated.logits)


@pytest.mark.parametrize("mode", ["recompute_softmax", "flipped_only_donor_weights", "all_site_donor_weights"])
@pytest.mark.parametrize("fixed", [True, False])
def test_self_replay_is_identity(mode: Mode, fixed: bool) -> None:
    model = _model()
    inputs = _inputs()
    base = model(*inputs, fixed_bucket_m=fixed, capture=True)
    valid = torch.ones(2, 6, dtype=torch.bool)
    again = model(*inputs, fixed_bucket_m=fixed, replay=_replay(base, mode, valid), capture=True)
    assert torch.equal(base.logits, again.logits)
    for a, b in zip(base.routes, again.routes, strict=True):
        assert torch.equal(a.indices, b.indices)
        assert torch.equal(a.weights, b.weights)
        assert torch.equal(a.native_indices, b.native_indices)


def test_forced_replay_changes_applied_but_not_native_route() -> None:
    model = _model()
    inputs = _inputs()
    base = model(*inputs, capture=True)
    forced = Override(
        indices=torch.tensor([0, 1], dtype=torch.int64).expand(2, 6, 2).contiguous(),
        mask=torch.ones(2, 6, dtype=torch.bool),
    )
    out = model(*inputs, replay={0: forced}, capture=True)
    assert torch.equal(out.routes[0].indices, forced.indices)
    assert torch.equal(out.routes[0].native_indices, base.routes[0].native_indices)
    assert (out.routes[0].weights.sum(-1) - 1).abs().max() < 1e-6
    assert torch.equal(out.attention[0], base.attention[0])


@pytest.mark.parametrize("change_ids", [False, True], ids=["weights_only", "changed_experts"])
@pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "dynamic"])
def test_replay_executes_requested_mixture(fixed: bool, change_ids: bool) -> None:
    """Replayed mixture equals sum_e g_e E_e(x), g_e = sum_s w_s [i_s = e], for requested (i, w)."""
    model = _model()
    inputs = _inputs()
    width = _TINY.hidden_size
    with torch.no_grad():
        base = model(*inputs, fixed_bucket_m=fixed, capture=True)
        base_route = base.routes[0]
        ids = (base_route.native_indices + 1) % 8 if change_ids else base_route.native_indices
        weights = torch.tensor([0.875, 0.125], dtype=torch.float32).expand(ids.shape).contiguous()
        request = Override(
            indices=ids,
            mask=torch.ones(ids.shape[:-1], dtype=torch.bool),
            mode="all_site_donor_weights",
            weights=weights,
        )
        out = model(*inputs, fixed_bucket_m=fixed, replay={0: request}, capture=True)
        route = out.routes[0]
        assert torch.equal(route.native_indices, base_route.native_indices)
        assert torch.equal(route.native_weights, base_route.native_weights)
        assert torch.equal(route.indices, ids)
        assert torch.equal(route.weights, weights)

        rows = base.normalized[0].reshape(-1, width)
        gate = torch.zeros(rows.shape[0], 8, dtype=torch.float64).scatter_add(
            1, ids.reshape(-1, 2), weights.reshape(-1, 2).double()
        )
        experts = torch.stack([model.expert(0, e, rows).double() for e in range(8)], dim=1)
        expected = torch.einsum("ne,neh->nh", gate, experts)
        assert (expected - base.mixture[0].reshape(-1, width).double()).abs().max() > 1e-5
        error = (out.mixture[0].reshape(-1, width).double() - expected).abs().max().item()
        assert error < 1e-5, f"max |replayed mixture - requested mixture| = {error:.3e}"
        assert not torch.equal(out.logits, base.logits)


def test_empty_replay_is_native() -> None:
    model = _model()
    inputs = _inputs()
    assert torch.equal(model(*inputs).logits, model(*inputs, replay={}).logits)


def test_capture_skips_trace_construction() -> None:
    """Default forward returns bare `Logits` and builds no layer step or expanded route."""
    model = _model()
    inputs = _inputs()
    layers = _TINY.layers
    with (
        mock.patch("progen3_moe.model._expand", wraps=_expand) as expand,
        mock.patch("progen3_moe.model._Step", wraps=_Step) as step,
    ):
        plain: Logits = model(*inputs)
        assert (expand.call_count, step.call_count) == (0, 0)
        traced: Output = model(*inputs, capture=True)
        assert (expand.call_count, step.call_count) == (layers, layers)
        after: Logits = model(*inputs)
        assert (expand.call_count, step.call_count) == (layers, layers)
    assert type(plain) is type(after) is Logits
    assert [f.name for f in dataclasses.fields(plain)] == ["logits"]
    assert type(traced) is Output
    assert len(traced.routes) == len(traced.attention) == len(traced.mixture) == layers
    assert torch.equal(plain.logits, traced.logits) and torch.equal(after.logits, traced.logits)


@pytest.mark.parametrize("fp32_router", [False, True], ids=["native_router", "fp32_router"])
@pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "dynamic"])
def test_capture_preserves_replay_logits(fixed: bool, fp32_router: bool) -> None:
    """`capture` leaves native and same-id donor-weight replay logits bitwise unchanged."""
    model = _model()
    ids, positions = _inputs()
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[1, 4:] = False
    run = functools.partial(
        model, ids, positions, valid=valid, fixed_bucket_m=fixed, fp32_router=fp32_router
    )
    native: Output = run(capture=True)
    donor = torch.tensor([0.875, 0.125], dtype=torch.float32).expand(2, 6, 2).contiguous()
    request = Override(
        indices=native.routes[0].native_indices,
        mask=valid.clone(),
        mode="all_site_donor_weights",
        weights=donor,
    )
    replayed: Output = run(replay={0: request}, capture=True)
    assert torch.equal(run().logits, native.logits)
    assert torch.equal(run(replay={0: request}).logits, replayed.logits)
    assert torch.equal(replayed.routes[0].indices, native.routes[0].indices)
    assert torch.equal(replayed.routes[0].weights[valid], donor[valid])
    assert not torch.equal(native.routes[0].weights[valid], donor[valid])
    assert not torch.equal(replayed.logits[valid], native.logits[valid])


def test_padding_is_excluded() -> None:
    model = _model()
    ids, positions = _inputs(batch=1, seq=6)
    valid = torch.tensor([[True, True, True, True, False, False]])
    padded = model(ids, positions, valid=valid, capture=True)
    short = model(ids[:, :4], positions[:, :4], capture=True)
    assert (padded.logits[:, :4] - short.logits).abs().max() < 5e-5
    for layer, route in enumerate(padded.routes):
        assert torch.equal(route.indices[:, :4], short.routes[layer].indices)
        assert (route.indices[:, 4:] == -1).all()
        assert (route.native_indices[:, 4:] == -1).all()
        assert (route.weights[:, 4:] == 0).all() and (route.native_weights[:, 4:] == 0).all()
        assert (route.logit_margin[:, 4:] == 0).all() and (route.prob_margin[:, 4:] == 0).all()
        assert (padded.mixture[layer][:, 4:] == 0).all()
    assert torch.isfinite(padded.logits).all()


def test_padded_override_entries_are_ignored() -> None:
    model = _model()
    ids, positions = _inputs(batch=1, seq=6)
    valid = torch.tensor([[True, True, True, True, False, False]])
    base = model(ids, positions, valid=valid, capture=True)
    garbage = torch.full((1, 6, 2), 99, dtype=torch.int64)
    garbage[:, :4] = base.routes[0].indices[:, :4]
    override = Override(indices=garbage, mask=torch.ones(1, 6, dtype=torch.bool))
    out = model(ids, positions, valid=valid, replay={0: override})
    assert torch.equal(out.logits, base.logits)


def test_low_source_donor_weights_transfer_to_float32_recipient() -> None:
    model = _model()
    ids, positions = _inputs()
    base = model(ids, positions, capture=True)
    donor = torch.tensor([0.75, 0.25390625], dtype=torch.float32).expand(*ids.shape, 2).contiguous()
    routes = tuple(dataclasses.replace(r, weights=donor.clone(), low_precision=True) for r in base.routes)
    replay = overrides(routes, mode="all_site_donor_weights")
    assert all(o.low_precision for o in replay.values())
    out = model(ids, positions, replay=replay, capture=True)
    for route in out.routes:
        assert route.low_precision
        assert route.weights.dtype == torch.float32
        assert torch.equal(route.weights, donor)
    unmarked = {k: dataclasses.replace(o, low_precision=False) for k, o in replay.items()}
    with pytest.raises(ValueError, match="donor weights"):
        model(ids, positions, replay=unmarked)

    indices_only = overrides(base.routes, mode="recompute_softmax")
    assert not any(o.low_precision for o in indices_only.values())
    recomputed = model(ids, positions, replay=indices_only, capture=True)
    assert not any(r.low_precision for r in recomputed.routes)
    assert all(r.weights.dtype == torch.float32 for r in recomputed.routes)


def test_malformed_overrides_are_rejected_where_applied() -> None:
    model = _model()
    ids, positions = _inputs(batch=1, seq=6)
    ones = torch.ones(1, 6, dtype=torch.bool)
    base = torch.tensor([0, 1], dtype=torch.int64).expand(1, 6, 2).contiguous()
    even = torch.full((1, 6, 2), 0.5)
    duplicate = Override(torch.zeros(1, 6, 2, dtype=torch.int64), ones)
    with pytest.raises(ValueError):
        model(ids, positions, replay={0: duplicate})
    for bad in (float("nan"), float("inf"), 1.5, -0.5):
        weights = even.clone()
        weights[0, 2, 0] = bad
        with pytest.raises(ValueError):
            model(ids, positions, replay={1: Override(base, ones, weights=weights)})
    with pytest.raises(ValueError):
        model(ids, positions, replay={0: Override(base, ones, weights=torch.full((1, 6, 2), 0.4))})
    model(ids, positions, replay={0: Override(base, ones, weights=even)})


def test_malformed_override_entries_on_padding_or_unmasked_sites_are_ignored() -> None:
    model = _model()
    ids, positions = _inputs(batch=1, seq=6)
    valid = torch.tensor([[True, True, True, True, False, False]])
    indices = torch.tensor([0, 1], dtype=torch.int64).expand(1, 6, 2).contiguous()
    indices[:, 4:] = 0
    indices[:, 1] = 0
    mask = torch.tensor([[True, False, True, True, True, True]])
    weights = torch.full((1, 6, 2), 0.5)
    weights[:, 4:] = float("nan")
    weights[:, 1] = 7.0
    model(ids, positions, valid=valid, replay={0: Override(indices, mask, weights=weights)})


def test_malformed_inputs_are_rejected() -> None:
    model = _model()
    ids, positions = _inputs()
    with pytest.raises(ValueError):
        model(ids.float(), positions)
    with pytest.raises(ValueError):
        model(ids, positions[:, :3])
    with pytest.raises(ValueError):
        model(ids, positions, valid=torch.zeros(2, 6, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(ids, positions, valid=torch.ones(2, 5, dtype=torch.bool))
    good = Override(torch.zeros(2, 6, 2, dtype=torch.int64), torch.ones(2, 6, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(ids, positions, replay={2: good})
    with pytest.raises(ValueError):
        model(ids, positions, replay={-1: good})
    short = Override(torch.zeros(2, 5, 2, dtype=torch.int64), torch.ones(2, 5, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(ids, positions, replay={0: short})
    out_of_range = Override(torch.full((2, 6, 2), 8, dtype=torch.int64), torch.ones(2, 6, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(ids, positions, replay={0: out_of_range})
    with pytest.raises(ValueError):
        model.expert(2, 0, torch.zeros(1, 16))
    with pytest.raises(ValueError):
        model.expert(0, 8, torch.zeros(1, 16))
    with pytest.raises(ValueError):
        model.expert(0, 0, torch.zeros(1, 15))


def test_failed_forward_does_not_contaminate_next_pass() -> None:
    model = _model()
    inputs = _inputs()
    base = model(*inputs, capture=True)
    bad = Override(torch.full((2, 6, 2), 8, dtype=torch.int64), torch.ones(2, 6, dtype=torch.bool))
    with pytest.raises(ValueError):
        model(*inputs, replay={1: bad})
    with pytest.raises(ValueError):
        model(*inputs, valid=torch.zeros(2, 6, dtype=torch.bool))
    after = model(*inputs, capture=True)
    assert torch.equal(base.logits, after.logits)
    for a, b in zip(base.routes, after.routes, strict=True):
        assert torch.equal(a.indices, b.indices) and torch.equal(a.weights, b.weights)


def _precision_flags() -> tuple[str, bool, bool]:
    """Float32 matmul level, CUDA matmul TF32 flag and cuDNN TF32 flag."""
    return (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )


def test_precision_controls() -> None:
    original_level, original_cuda, original_cudnn = _precision_flags()
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.allow_tf32 = True
        precision_controls()
        assert torch.get_float32_matmul_precision() == "highest"
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_cuda
        torch.backends.cudnn.allow_tf32 = original_cudnn
        torch.set_float32_matmul_precision(original_level)


@pytest.mark.parametrize("level", ["highest", "high", "medium"])
@pytest.mark.parametrize("cudnn", [False, True])
def test_precision_scope_restores_flags(level: str, cudnn: bool) -> None:
    """Scope pins ('highest', False, False); every exit restores the preceding triple."""
    original_level, original_cuda, original_cudnn = _precision_flags()
    changed = "high" if level == "medium" else "medium"
    try:
        torch.set_float32_matmul_precision(level)
        torch.backends.cudnn.allow_tf32 = cudnn
        start = _precision_flags()
        assert start[0] == level and start[2] == cudnn

        with precision_scope():
            assert _precision_flags() == ("highest", False, False)
            torch.set_float32_matmul_precision(changed)
            torch.backends.cudnn.allow_tf32 = not cudnn
        assert _precision_flags() == start

        with precision_scope():
            torch.set_float32_matmul_precision(changed)
            torch.backends.cudnn.allow_tf32 = not cudnn
            middle = _precision_flags()
            with precision_scope():
                assert _precision_flags() == ("highest", False, False)
                torch.set_float32_matmul_precision(level)
                torch.backends.cudnn.allow_tf32 = cudnn
            assert _precision_flags() == middle
        assert _precision_flags() == start

        with pytest.raises(RuntimeError, match="inside scope"), precision_scope():
            torch.set_float32_matmul_precision(changed)
            torch.backends.cudnn.allow_tf32 = not cudnn
            raise RuntimeError("inside scope")
        assert _precision_flags() == start
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_cuda
        torch.backends.cudnn.allow_tf32 = original_cudnn
        torch.set_float32_matmul_precision(original_level)


def test_tensor_results_use_identity() -> None:
    """Results holding tensors compare by identity, never through an elementwise truth value."""
    model = _model()
    first, second = model(*_inputs(), capture=True), model(*_inputs(), capture=True)
    assert torch.equal(first.logits, second.logits)
    assert torch.equal(first.routes[0].indices, second.routes[0].indices)
    assert first != second
    assert dataclasses.replace(first) != first
    assert first.routes[0] != second.routes[0]
    assert dataclasses.replace(first.routes[0]) != first.routes[0]
    assert dataclasses.replace(_TINY) == _TINY


def test_config_rejects_invalid_widths() -> None:
    with pytest.raises(ValueError):
        Config(hidden_size=18, heads=4)
    with pytest.raises(ValueError):
        Config(hidden_size=12, heads=4)
    with pytest.raises(ValueError):
        Config(layers=0)
    with pytest.raises(ValueError):
        Config(eps=0.0)
    with pytest.raises(ValueError):
        Config(theta=float("inf"))


@pytest.mark.parametrize(
    "pins",
    [
        dataclasses.replace(_pins(), repo="owner/other-model"),
        dataclasses.replace(_pins(), repo="owner/progen3-339m"),
        dataclasses.replace(_pins(), repo="profluent-bio/progen3-339m"),
        dataclasses.replace(_pins(), revision="0" * 40),
        dataclasses.replace(_pins(), storage_dtype="torch.float32"),
        dataclasses.replace(_pins(), parameters=339245567),
        dataclasses.replace(_pins(), tensors=174),
    ],
)
def test_malformed_pins_fail_before_any_file_access(tmp_path: Path, pins: ModelPins) -> None:
    with pytest.raises(ValueError):
        load_model(tmp_path / "absent", pins)


def test_pinned_file_set_and_weights_digest_are_enforced(tmp_path: Path) -> None:
    pins = _pins()
    config, generation, weights = pins.files
    wrong_digest = dataclasses.replace(weights, sha256="0" * 64)
    wrong_size = dataclasses.replace(weights, size=weights.size + 1)
    renamed = dataclasses.replace(generation, path="other.json")
    bad_config_digest = dataclasses.replace(config, sha256="0" * 64)
    bad_config_size = dataclasses.replace(config, size=config.size + 1)
    bad_generation_digest = dataclasses.replace(generation, sha256="0" * 64)
    bad_generation_size = dataclasses.replace(generation, size=generation.size + 1)
    for files in (
        (config, generation, wrong_digest),
        (config, generation, wrong_size),
        (config, renamed, weights),
        (config, weights),
        (bad_config_digest, generation, weights),
        (bad_config_size, generation, weights),
        (config, bad_generation_digest, weights),
        (config, bad_generation_size, weights),
    ):
        with pytest.raises(ValueError):
            load_model(tmp_path / "absent", dataclasses.replace(pins, files=files))


def test_valid_pins_reach_file_verification(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent", _pins())
