from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int64
from safetensors.torch import load_file
from torch import Tensor, nn

from .artifacts import ModelPins, verify_file
from .routing import LearnedRouter, Override, Route

__all__ = ["Config", "Logits", "Output", "ProGen3", "load_model", "precision_controls", "precision_scope"]

_VOCAB = 134
_SEQ_IDS = 512
_EXPERTS = 8
_TOP = 2
_INIT_STD = 0.02
_INIT_SEED = 0
_MODEL_NAME = "progen3-339m"
_REVISION = "21a54f71fbdec67fbb7021993831c070db93a381"
_STORAGE = "torch.bfloat16"
_PARAMETERS = 339245568
_TENSORS = 175
_WEIGHTS = "model.safetensors"
_WEIGHTS_SIZE = 678511536
_WEIGHTS_SHA = "10aa34ce04ce8ef4da0c82ef05c6ba3e41d0b06c3e493fe712173581e1237b88"
_NAMES = frozenset({"config.json", "generation_config.json", _WEIGHTS})
_REPO = f"Profluent-Bio/{_MODEL_NAME}"
_FILES = frozenset(
    {
        ("config.json", 1251, "474cec66e13283f7190da5a6800e5dcd2eee0bfc6d358aed40fea423fe729bab"),
        ("generation_config.json", 132, "d364e7a98f3682768bb8d8355259770ef5faac38bc2b439e55ec519fa35dcfed"),
        (_WEIGHTS, _WEIGHTS_SIZE, _WEIGHTS_SHA),
    }
)


@dataclass(frozen=True, slots=True)
class Config:
    """Decoder widths; head width is hidden_size / heads and must be even."""

    hidden_size: int = 512
    intermediate_size: int = 1536
    layers: int = 17
    heads: int = 8
    eps: float = 1e-5
    theta: float = 100000.0

    def __post_init__(self) -> None:
        for name in ("hidden_size", "intermediate_size", "layers", "heads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive int")
        if self.hidden_size % self.heads or (self.hidden_size // self.heads) % 2:
            raise ValueError("hidden_size must split into heads of even width")
        if not 0.0 < self.eps < math.inf or not 0.0 < self.theta < math.inf:
            raise ValueError("eps and theta must be positive and finite")


@dataclass(frozen=True, slots=True, eq=False)
class Logits:
    """Rank-3 logits promoted to at least float32."""

    logits: Float[Tensor, "batch seq vocab"]

    def __post_init__(self) -> None:
        if self.logits.ndim != 3:
            raise ValueError("logits must be rank 3")


@dataclass(frozen=True, slots=True, eq=False)
class Output(Logits):
    """Logits, final hidden state and per-layer residual terms, routes and norm states."""

    hidden: Float[Tensor, "batch seq hidden"]
    embedding: Float[Tensor, "batch seq hidden"]
    final: Float[Tensor, "batch seq hidden"]
    routes: tuple[Route, ...]
    attention: tuple[Float[Tensor, "batch seq hidden"], ...]
    mixture: tuple[Float[Tensor, "batch seq hidden"], ...]
    normalized: tuple[Float[Tensor, "batch seq hidden"], ...]
    pre_downcast: tuple[Float[Tensor, "batch seq hidden"], ...]

    def __post_init__(self) -> None:
        if self.logits.ndim != 3 or self.hidden.ndim != 3:
            raise ValueError("logits and hidden must be rank 3")
        layered = (self.routes, self.attention, self.mixture, self.normalized, self.pre_downcast)
        if len({len(t) for t in layered}) != 1:
            raise ValueError("per-layer tuples must have equal length")


@dataclass(frozen=True, slots=True, eq=False)
class _Step:
    attention: Float[Tensor, "batch seq hidden"]
    normalized: Float[Tensor, "batch seq hidden"]
    pre_downcast: Float[Tensor, "batch seq hidden"]
    mixture: Float[Tensor, "batch seq hidden"]
    route: Route


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dim, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return x * rsqrt(mean(x^2) + eps) * w rounded to x.dtype, and the unrounded float32 value."""
        wide = x.to(torch.promote_types(x.dtype, torch.float32))
        pre = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight.to(wide.dtype)
        return pre.to(x.dtype), pre


def _rotation(positions: Tensor, width: int, theta: float) -> tuple[Tensor, Tensor]:
    """cos and sin of position * theta^(-2j/width), computed in float32."""
    exponent = torch.arange(0, width, 2, dtype=torch.float32, device=positions.device) / width
    angle = positions.to(torch.float32).unsqueeze(-1) * theta ** (-exponent)
    both = torch.cat((angle, angle), dim=-1)
    return both.cos(), both.sin()


def _rotate(t: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    wide = torch.promote_types(t.dtype, torch.float32)
    tf = t.to(wide)
    half = tf.shape[-1] // 2
    swapped = torch.cat((-tf[..., half:], tf[..., :half]), dim=-1)
    return (tf * cos.unsqueeze(2).to(wide) + swapped * sin.unsqueeze(2).to(wide)).to(t.dtype)


def _causal(valid: Tensor) -> Tensor:
    """Boolean (batch, 1, seq, seq) mask: causal among valid tokens, diagonal always allowed."""
    n = valid.shape[1]
    tri = torch.ones((n, n), dtype=torch.bool, device=valid.device).tril()
    eye = torch.eye(n, dtype=torch.bool, device=valid.device)
    return ((tri & valid.unsqueeze(1) & valid.unsqueeze(2)) | eye).unsqueeze(1)


def _scatter(rows: Tensor, index: Tensor, total: int, fill: float, dtype: torch.dtype) -> Tensor:
    """Place rows at index in a fresh (total, ...) tensor filled with fill."""
    out = torch.full((total, *rows.shape[1:]), fill, dtype=dtype, device=rows.device)
    return out.index_copy(0, index, rows.to(dtype))


def _expand(route: Route, index: Tensor, batch: int, seq: int) -> Route:
    total = batch * seq
    wide = (batch, seq, _TOP)
    flat = (batch, seq)
    return Route(
        indices=_scatter(route.indices, index, total, -1, torch.int64).view(wide),
        weights=_scatter(route.weights, index, total, 0.0, torch.float32).view(wide),
        logit_margin=_scatter(route.logit_margin, index, total, 0.0, torch.float32).view(flat),
        prob_margin=_scatter(route.prob_margin, index, total, 0.0, torch.float32).view(flat),
        native_indices=_scatter(route.native_indices, index, total, -1, torch.int64).view(wide),
        native_weights=_scatter(route.native_weights, index, total, 0.0, torch.float32).view(wide),
        low_precision=route.low_precision,
    )


def _stage(override: Override, index: Tensor) -> Override:
    return Override(
        indices=override.indices.reshape(-1, _TOP).index_select(0, index),
        mask=override.mask.reshape(-1).index_select(0, index),
        mode=override.mode,
        weights=None if override.weights is None else override.weights.reshape(-1, _TOP).index_select(0, index),
        low_precision=override.low_precision,
    )


def _check_override(override: Override, batch: int, seq: int, valid: Tensor) -> Tensor:
    """Scalar flag: ids outside [0,8), repeated ids, or weights outside [0,1] or off unit sum, on applied sites."""
    if override.indices.shape != (batch, seq, _TOP) or override.mask.shape != (batch, seq):
        raise ValueError("override must have indices (batch, seq, 2) and mask (batch, seq)")
    if override.weights is not None and override.weights.shape != override.indices.shape:
        raise ValueError("override weights must match indices")
    site = override.mask & valid
    active = site.unsqueeze(-1)
    idx = override.indices
    bad = (((idx < 0) | (idx >= _EXPERTS)) & active).any() | ((idx[..., 0] == idx[..., 1]) & site).any()
    w = override.weights
    if w is not None:
        tol = 2.0**-6 if override.low_precision or w.dtype == torch.bfloat16 else 1e-6
        wide = w.to(torch.float64)
        sums = torch.where(active, wide, torch.zeros_like(wide)).sum(-1)
        unit = torch.isfinite(w) & (w >= 0) & (w <= 1)
        off = ~((sums - 1).abs() <= tol)
        bad = bad | (~unit & active).any() | (off & site).any()
    return bad


class _Attention(nn.Module):
    def __init__(self, config: Config, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        h = config.hidden_size
        self.heads = config.heads
        self.q_proj = nn.Linear(h, h, bias=False, dtype=dtype, device=device)
        self.k_proj = nn.Linear(h, h, bias=False, dtype=dtype, device=device)
        self.v_proj = nn.Linear(h, h, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(h, h, bias=False, dtype=dtype, device=device)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor) -> Tensor:
        batch, seq, hidden = x.shape
        shape = (batch, seq, self.heads, hidden // self.heads)
        q = _rotate(F.linear(x, self.q_proj.weight).view(shape), cos, sin).transpose(1, 2)
        k = _rotate(F.linear(x, self.k_proj.weight).view(shape), cos, sin).transpose(1, 2)
        v = F.linear(x, self.v_proj.weight).view(shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return F.linear(out.transpose(1, 2).reshape(batch, seq, hidden), self.o_proj.weight)


class _ExpertBank(nn.Module):
    def __init__(self, hidden: int, ffn: int, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        self.ffn = ffn
        self.w1 = nn.Parameter(torch.empty(_EXPERTS * ffn, hidden, dtype=dtype, device=device))
        self.v1 = nn.Parameter(torch.empty(_EXPERTS * ffn, hidden, dtype=dtype, device=device))
        self.w2 = nn.Parameter(torch.empty(_EXPERTS * ffn, hidden, dtype=dtype, device=device))

    def single(self, expert: int, x: Tensor) -> Tensor:
        """SwiGLU expert: (silu(x W1^T) * (x V1^T)) W2 for rows x."""
        shape = (_EXPERTS, self.ffn, self.w1.shape[1])
        gate = F.linear(x, self.w1.view(shape)[expert])
        up = F.linear(x, self.v1.view(shape)[expert])
        return F.linear(F.silu(gate) * up, self.w2.view(shape)[expert].t())


class _Experts(nn.Module):
    def __init__(self, hidden: int, ffn: int, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        self.mlp = _ExpertBank(hidden, ffn, dtype=dtype, device=device)


class _Moe(nn.Module):
    def __init__(self, config: Config, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        self.router = LearnedRouter(config.hidden_size, dtype=dtype, device=device)
        self.experts = _Experts(config.hidden_size, config.intermediate_size, dtype=dtype, device=device)

    def mix(self, x: Tensor, route: Route, *, fixed: bool) -> Tensor:
        """sum_s w_s E_{i_s}(x), weights applied in x.dtype, accumulated in float32 by ascending expert."""
        acc = torch.promote_types(x.dtype, torch.float32)
        out = torch.zeros(x.shape, dtype=acc, device=x.device)
        idx, wts = route.indices, route.weights
        bank = self.experts.mlp
        if fixed:
            none = torch.zeros((), dtype=acc, device=x.device)
            for expert in range(_EXPERTS):
                full = bank.single(expert, x)
                for slot in range(_TOP):
                    term = (full * wts[:, slot].unsqueeze(-1)).to(acc)
                    out = out + torch.where((idx[:, slot] == expert).unsqueeze(-1), term, none)
            return out.to(x.dtype)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts: list[int] = torch.bincount(flat, minlength=_EXPERTS).tolist()
        token = order // _TOP
        chunks = torch.split(x.index_select(0, token), counts, dim=0)
        parts = [bank.single(e, c) for e, c in enumerate(chunks) if c.shape[0] > 0]
        weighted = torch.cat(parts) * wts.reshape(-1)[order].unsqueeze(-1)
        return out.index_add(0, token, weighted.to(acc)).to(x.dtype)


class _Layer(nn.Module):
    def __init__(self, config: Config, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(config.hidden_size, config.eps, dtype=dtype, device=device)
        self.self_attn = _Attention(config, dtype=dtype, device=device)
        self.post_attention_layernorm = _RMSNorm(config.hidden_size, config.eps, dtype=dtype, device=device)
        self.block_sparse_moe = _Moe(config, dtype=dtype, device=device)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, mask: Tensor, index: Tensor,
        *, fixed: bool, fp32_router: bool,
        override: Override | None, steps: list[_Step] | None,
    ) -> Tensor:
        """Next residual x + attention + mixture, with the layer terms appended to `steps` when given."""
        batch, seq, hidden = x.shape
        attention: Tensor = self.self_attn(self.input_layernorm(x)[0], cos, sin, mask)
        mid = x + attention
        normalized, pre_downcast = self.post_attention_layernorm(mid)
        rows = normalized.reshape(-1, hidden).index_select(0, index)
        pre_rows = pre_downcast.reshape(-1, hidden).index_select(0, index) if fp32_router else None
        moe = self.block_sparse_moe
        route = moe.router(rows, pre_downcast=pre_rows, override=override)
        mixed = moe.mix(rows, route, fixed=fixed)
        mixture = _scatter(mixed, index, batch * seq, 0, x.dtype).view(batch, seq, hidden)
        next_x = mid + mixture
        if steps is not None:
            expanded = _expand(route, index, batch, seq)
            steps.append(_Step(attention, normalized, pre_downcast, mixture, expanded))
        return next_x


class _Backbone(nn.Module):
    def __init__(self, config: Config, *, dtype: torch.dtype, device: str | torch.device) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(_VOCAB, config.hidden_size, dtype=dtype, device=device)
        self.embed_seq_id = nn.Embedding(_SEQ_IDS, config.hidden_size, dtype=dtype, device=device)
        self.layers = nn.ModuleList([_Layer(config, dtype=dtype, device=device) for _ in range(config.layers)])
        self.norm = _RMSNorm(config.hidden_size, config.eps, dtype=dtype, device=device)


class ProGen3(nn.Module):
    """Forward-only mixture-of-experts decoder with top-2 routing over 8 experts."""

    def __init__(
        self,
        config: Config,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = _Backbone(config, dtype=dtype, device="meta")
        self.lm_head = nn.Linear(config.hidden_size, _VOCAB, bias=False, dtype=dtype, device="meta")
        self.mlm_head = nn.Linear(config.hidden_size, _VOCAB, bias=False, dtype=dtype, device="meta")
        target = torch.device(device)
        if target.type != "meta":
            self.to_empty(device=target)
            self._initialize()

    def _initialize(self) -> None:
        gen = torch.Generator().manual_seed(_INIT_SEED)
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name.endswith("norm.weight"):
                    param.fill_(1.0)
                else:
                    param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * _INIT_STD)

    def forward(
        self,
        ids: Int64[Tensor, "batch seq"],
        positions: Int64[Tensor, "batch seq"],
        *,
        valid: Bool[Tensor, "batch seq"] | None = None,
        fixed_bucket_m: bool = True,
        fp32_router: bool = False,
        replay: Mapping[int, Override] | None = None,
        capture: bool = False,
    ) -> Logits:
        """Promoted logits, or an Output carrying the per-layer trace when `capture` is true."""
        if ids.ndim != 2 or ids.dtype != torch.int64:
            raise ValueError("ids must be int64 with shape (batch, seq)")
        if positions.shape != ids.shape or positions.dtype != torch.int64:
            raise ValueError("positions must be int64 with the shape of ids")
        batch, seq = ids.shape
        keep = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid
        if keep.shape != ids.shape or keep.dtype != torch.bool:
            raise ValueError("valid must be bool with the shape of ids")
        if valid is None:
            index = torch.arange(batch * seq, device=ids.device)
        else:
            index = torch.nonzero(keep.reshape(-1), as_tuple=True)[0]
        if index.numel() == 0:
            raise ValueError("valid must contain at least one true entry")
        staged: list[Override | None] = [None] * self.config.layers
        flags: list[Tensor] = []
        for layer, override in (replay or {}).items():
            if not 0 <= layer < self.config.layers:
                raise ValueError(f"replay layer {layer} is outside [0, {self.config.layers})")
            flags.append(_check_override(override, batch, seq, keep))
            staged[layer] = _stage(override, index)
        if flags and bool(torch.stack(flags).any()):
            raise ValueError("override ids must be distinct in [0, 8) and donor weights finite, in [0, 1], summing to 1")

        x = self.model.embed_tokens(ids) + self.model.embed_seq_id(torch.zeros_like(ids))
        embedding = x if capture else None
        cos, sin = _rotation(positions, self.config.hidden_size // self.config.heads, self.config.theta)
        mask = _causal(keep)
        steps: list[_Step] | None = [] if capture else None
        for i, module in enumerate(self.model.layers):
            x = cast(_Layer, module)(
                x, cos, sin, mask, index,
                fixed=fixed_bucket_m, fp32_router=fp32_router,
                override=staged[i], steps=steps,
            )
        hidden = self.model.norm(x)[0]
        logits = F.linear(hidden, self.lm_head.weight)
        promoted = logits.to(torch.promote_types(logits.dtype, torch.float32))
        if steps is None or embedding is None:
            return Logits(promoted)
        return Output(
            logits=promoted,
            hidden=hidden,
            embedding=embedding,
            final=x,
            routes=tuple(s.route for s in steps),
            attention=tuple(s.attention for s in steps),
            mixture=tuple(s.mixture for s in steps),
            normalized=tuple(s.normalized for s in steps),
            pre_downcast=tuple(s.pre_downcast for s in steps),
        )

    def expert(
        self, layer: int, expert: int, x: Float[Tensor, "rows hidden"]
    ) -> Float[Tensor, "rows hidden"]:
        """Native output of one expert on rows x with shape (rows, hidden)."""
        if not 0 <= layer < self.config.layers or not 0 <= expert < _EXPERTS:
            raise ValueError("layer or expert out of range")
        if x.ndim != 2 or x.shape[1] != self.config.hidden_size:
            raise ValueError("x must have shape (rows, hidden)")
        module = cast(_Layer, self.model.layers[layer])
        return module.block_sparse_moe.experts.mlp.single(expert, x)


def precision_controls() -> None:
    """Set highest float32 matmul precision and disable TF32 in CUDA matmul and cuDNN, process-wide."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


@contextmanager
def precision_scope() -> Iterator[None]:
    """Apply `precision_controls` process-wide across load and inference, then restore prior settings.
    The matmul level is restored last because restoring TF32 alone maps medium to high.
    """
    matmul = torch.get_float32_matmul_precision()
    cuda_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    try:
        precision_controls()
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = cuda_tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(matmul)


def _check_pins(pins: ModelPins) -> None:
    if pins.repo != _REPO:
        raise ValueError("pins.repo does not name the expected model")
    if pins.revision != _REVISION:
        raise ValueError("pins.revision differs from the expected revision")
    if pins.storage_dtype != _STORAGE or pins.parameters != _PARAMETERS or pins.tensors != _TENSORS:
        raise ValueError("pins storage dtype, parameter count or tensor count differ from the expected values")
    if len(pins.files) != len(_NAMES) or {f.path for f in pins.files} != _NAMES:
        raise ValueError("pins must list exactly the three expected files")
    if {(f.path, f.size, f.sha256) for f in pins.files} != _FILES:
        raise ValueError("file sizes or digests differ from the immutable pins")


def load_model(
    directory: Path,
    pins: ModelPins,
    *,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> ProGen3:
    """Load the 175 pinned BF16 tensors with strict=True. A non-BF16 `dtype` changes only the arithmetic.
    Applies `precision_controls` process-wide and persistently, unlike `precision_scope`.
    """
    _check_pins(pins)
    paths = {pin.path: verify_file(directory, pin) for pin in pins.files}
    precision_controls()
    state = load_file(str(paths[_WEIGHTS]), device="cpu")
    model = ProGen3(Config(), dtype=torch.bfloat16, device="meta")
    expected = {name: tensor.shape for name, tensor in model.state_dict().items()}
    if len(state) != _TENSORS or state.keys() != expected.keys():
        raise ValueError("checkpoint tensor names differ from the expected schema")
    for name, tensor in state.items():
        if tensor.dtype != torch.bfloat16 or tensor.shape != expected[name]:
            raise ValueError(f"{name}: expected bfloat16 with shape {tuple(expected[name])}")
    if sum(tensor.numel() for tensor in state.values()) != _PARAMETERS:
        raise ValueError("checkpoint parameter count differs from the pins")
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device=device, dtype=dtype).eval()
