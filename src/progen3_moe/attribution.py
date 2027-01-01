from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int64
from torch import Tensor

from .model import Output, ProGen3

__all__ = ["Attribution", "Midpoint", "fixed_rms", "midpoint"]

_EXPERTS = 8
_HIDDEN_TOL = 1e-5
_REL_TOL = 1e-5
_CLOSURE_TOL = 1e-11
_TARGETS: Final = "targets"


@dataclass(frozen=True, slots=True, eq=False)
class Attribution:
    """Fixed-scale logit terms: embedding, attention (L,B,T,V), expert slots (L,2,B,T,V), and replay errors."""

    embed_logits: Float[Tensor, "batch seq vocab"]
    attn_logits: Float[Tensor, "layers batch seq vocab"]
    expert_logits: Float[Tensor, "layers 2 batch seq vocab"]
    reconstructed_logits: Float[Tensor, "batch seq vocab"]
    reconstructed_hidden: Float[Tensor, "batch seq hidden"]
    max_hidden_state_diff: float
    max_abs_logit_diff: float
    max_rel_logit_diff: float

    def __post_init__(self) -> None:
        diffs = (self.max_hidden_state_diff, self.max_abs_logit_diff, self.max_rel_logit_diff)
        if not all(math.isfinite(v) and v >= 0.0 for v in diffs):
            raise ValueError("replay errors must be finite and nonnegative")
        if self.attn_logits.ndim != 4 or self.expert_logits.ndim != 5:
            raise ValueError("attention terms are (L,B,T,V) and expert terms (L,2,B,T,V)")


@dataclass(frozen=True, slots=True, eq=False)
class Midpoint:
    """Per-target log p_native(y) - log p_replayed(y): embedding, attention, expert and normalization terms
    plus gap give the first-order change; adding remainder gives exact."""

    embedding: Float[Tensor, _TARGETS]
    attention: Float[Tensor, "layers targets"]
    experts: Float[Tensor, "layers 8 targets"]
    normalization: Float[Tensor, _TARGETS]
    gap: Float[Tensor, _TARGETS]
    remainder: Float[Tensor, _TARGETS]
    exact: Float[Tensor, _TARGETS]
    closure: float
    identity: float

    def __post_init__(self) -> None:
        flat = (self.embedding, self.normalization, self.gap, self.remainder, self.exact)
        if any(t.ndim != 1 or t.shape != self.exact.shape for t in flat):
            raise ValueError("per-target terms must be vectors of equal length")
        if self.attention.ndim != 2 or self.experts.ndim != 3:
            raise ValueError("attention is (L,T-1) and experts (L,8,T-1)")
        if not (math.isfinite(self.closure) and math.isfinite(self.identity)):
            raise ValueError("closure and identity must be finite")


def _raw_tol(model: ProGen3) -> float:
    return 5e-5 if model.config.layers == 17 else 1e-5


def _check(model: ProGen3, out: Output) -> None:
    """Reject traces with wrong layer count, unequal or compacted shapes, bad routes or non-finite float32 terms."""
    cfg = model.config
    if out.embedding.ndim != 3 or out.embedding.shape[-1] != cfg.hidden_size:
        raise ValueError("embedding must have shape (batch, seq, hidden)")
    shape = tuple(out.embedding.shape)
    if len(out.routes) != cfg.layers:
        raise ValueError("trace must hold every layer")
    terms = (out.embedding, out.final, *out.attention, *out.normalized)
    if any(tuple(t.shape) != shape for t in terms) or tuple(out.logits.shape[:2]) != shape[:2]:
        raise ValueError("padded or incomplete trace: term shapes are unequal")
    if out.logits.shape[-1] != model.lm_head.weight.shape[0]:
        raise ValueError("logits width must match the output head")
    if any(t.dtype != torch.float32 for t in (*terms, out.logits)):
        raise ValueError("trace terms must be float32")
    for route in out.routes:
        if tuple(route.indices.shape) != (*shape[:2], 2) or route.weights.shape != route.indices.shape:
            raise ValueError("routes must have shape (batch, seq, 2)")
        if route.weights.dtype != torch.float32:
            raise ValueError("route weights must be finite float32")
    checked = (*terms, out.logits)
    finite = torch.stack([torch.isfinite(t).all() for t in checked])
    bad_ids = torch.stack(
        [
            ((r.indices < 0) | (r.indices >= _EXPERTS)).any() | (r.indices[..., 0] == r.indices[..., 1]).any()
            for r in out.routes
        ]
    )
    finite_w = torch.stack([torch.isfinite(r.weights).all() for r in out.routes])
    flags = torch.cat([finite, ~bad_ids, finite_w]).tolist()
    n_terms, n_routes = len(checked), len(out.routes)
    if not all(flags[:n_terms]):
        raise ValueError("trace terms must be finite")
    if not all(flags[n_terms : n_terms + n_routes]):
        raise ValueError("route ids must be distinct and in [0, 8)")
    if not all(flags[n_terms + n_routes :]):
        raise ValueError("route weights must be finite float32")


def _writes(model: ProGen3, out: Output, fixed: bool) -> Tensor:
    """Weighted expert writes by expert id, (L,8,B,T,H); zero where the id is not routed."""
    batch, seq, hidden = out.embedding.shape
    layers: list[Tensor] = []
    host_ids = None if fixed else torch.stack([r.indices for r in out.routes]).cpu()
    for layer, (x, route) in enumerate(zip(out.normalized, out.routes, strict=True)):
        flat = x.reshape(-1, hidden)
        per_id: list[Tensor] = []
        for expert in range(_EXPERTS):
            hit = route.indices == expert
            rows = hit.any(dim=-1).reshape(-1)
            weight = (route.weights * hit).sum(dim=-1).reshape(-1, 1)
            if host_ids is None:
                y = model.expert(layer, expert, flat)
            else:
                select = torch.nonzero((host_ids[layer] == expert).any(dim=-1).reshape(-1)).squeeze(1)
                y = torch.zeros_like(flat)
                if select.shape[0] > 0:
                    select = select.to(flat.device)
                    y = y.index_copy(0, select, model.expert(layer, expert, flat.index_select(0, select)))
            per_id.append(torch.where(rows[:, None], y * weight, torch.zeros_like(y)))
        layers.append(torch.stack(per_id))
    return torch.stack(layers).reshape(len(layers), _EXPERTS, batch, seq, hidden)


def _slots(out: Output, writes: Tensor) -> Tensor:
    """Gather id-ordered writes into routed slot order, (L,2,B,T,H)."""
    idx = torch.stack([r.indices for r in out.routes]).permute(0, 3, 1, 2).unsqueeze(-1)
    return writes.gather(1, idx.expand(-1, -1, -1, -1, writes.shape[-1]))


def _hidden(out: Output, writes: Tensor) -> Tensor:
    """Residual stream rebuilt in forward order: h += attention, then h += summed expert writes."""
    moe = writes.sum(dim=1)
    h = out.embedding.clone()
    for layer, attn in enumerate(out.attention):
        h = h + attn
        h = h + moe[layer]
    return h


def _scale(model: ProGen3, out: Output) -> Tensor:
    return torch.rsqrt(out.final.pow(2).mean(dim=-1, keepdim=True) + model.config.eps)


def _decompose(model: ProGen3, out: Output, writes: Tensor) -> Attribution:
    inv = _scale(model, out)
    gamma = model.model.norm.weight
    head = model.lm_head.weight

    def project(v: Tensor) -> Tensor:
        return F.linear((v * inv) * gamma, head)

    embed = project(out.embedding)
    attn = project(torch.stack(list(out.attention)))
    expert = project(_slots(out, writes))
    recon = embed + attn.sum(dim=0) + expert.sum(dim=(0, 1))
    hidden = _hidden(out, writes)
    abs_err = (recon - out.logits).abs()
    hidden_err, abs_max, rel_max = torch.stack(
        [
            (hidden - out.final).abs().max().double(),
            abs_err.max().double(),
            (abs_err / out.logits.abs().clamp_min(1.0)).max().double(),
        ]
    ).tolist()
    ok = (
        hidden_err < _HIDDEN_TOL
        and abs_max < _raw_tol(model)
        and rel_max < _REL_TOL
        and math.isfinite(hidden_err + abs_max + rel_max)
    )
    if not ok:
        raise ValueError(
            f"fixed-scale replay violated: hidden {hidden_err}, absolute {abs_max}, relative {rel_max}"
        )
    return Attribution(embed, attn, expert, recon, hidden, hidden_err, abs_max, rel_max)


def fixed_rms(model: ProGen3, output: Output, *, fixed_bucket_m: bool = True) -> Attribution:
    """Logit terms with the final RMS scale held at output.final; terms sum to the logits within tolerance."""
    with torch.inference_mode():
        _check(model, output)
        return _decompose(model, output, _writes(model, output, fixed_bucket_m))


def midpoint(
    model: ProGen3,
    native: Output,
    replayed: Output,
    token_ids: Int64[Tensor, "batch seq"],
    *,
    fixed_bucket_m: bool = True,
) -> Midpoint:
    """Midpoint split of z_native - z_replayed into component and scale terms, projected per target on
    onehot(y) - (p_native + p_replayed)/2; alpha is the inverse RMS scale."""
    with torch.inference_mode():
        _check(model, native)
        _check(model, replayed)
        batch, seq = native.embedding.shape[:2]
        if (
            tuple(replayed.embedding.shape[:2]) != (batch, seq)
            or tuple(replayed.logits.shape) != tuple(native.logits.shape)
        ):
            raise ValueError("both runs must have equal shapes")
        if batch != 1 or seq < 2:
            raise ValueError("midpoint takes one sequence with at least two tokens")
        if token_ids.dtype != torch.int64 or tuple(token_ids.shape) != (batch, seq):
            raise ValueError("ids must be int64 with the shape of the runs")
        vocab = native.logits.shape[-1]
        if bool(((token_ids < 0) | (token_ids >= vocab)).any()):
            raise ValueError("ids must lie in the vocabulary")
        writes_native = _writes(model, native, fixed_bucket_m)
        writes_replayed = _writes(model, replayed, fixed_bucket_m)
        recon_native = _decompose(model, native, writes_native).reconstructed_logits
        recon_replayed = _decompose(model, replayed, writes_replayed).reconstructed_logits
        gamma = model.model.norm.weight
        head = model.lm_head.weight
        alpha_native, alpha_replayed = _scale(model, native), _scale(model, replayed)
        alpha_bar, d_alpha = 0.5 * (alpha_native + alpha_replayed), alpha_native - alpha_replayed

        def read(v: Tensor) -> Tensor:
            return F.linear(v * gamma, head)

        def split(x_native: Tensor, x_replayed: Tensor) -> tuple[Tensor, Tensor]:
            return alpha_bar * read(x_native - x_replayed), d_alpha * read(0.5 * (x_native + x_replayed))

        embed, embed_scale = split(native.embedding, replayed.embedding)
        attn, attn_scale = split(torch.stack(list(native.attention)), torch.stack(list(replayed.attention)))
        expert, expert_scale = split(writes_native, writes_replayed)
        norm = embed_scale + attn_scale.sum(dim=0) + expert_scale.sum(dim=(0, 1))
        total = embed + attn.sum(dim=0) + expert.sum(dim=(0, 1)) + norm
        identity = float((total - (recon_native - recon_replayed)).abs().max())
        tol = _raw_tol(model)
        if not identity < tol:
            raise ValueError(f"midpoint identity violated: {identity} >= {tol}")

        z_native, z_replayed = native.logits.double(), replayed.logits.double()
        dz = z_native - z_replayed
        parts = (embed.double(), attn.double(), expert.double(), norm.double())
        gap = dz - (parts[0] + parts[1].sum(dim=0) + parts[2].sum(dim=(0, 1)) + parts[3])
        gap_max = float(gap.abs().max())
        if not gap_max < 2.0 * tol + identity:
            raise ValueError(
                f"reconstruction gap {gap_max} exceeds twice the replay limit plus identity error"
            )
        target = token_ids[:, 1:]
        p_native = torch.softmax(z_native[:, :-1], dim=-1)
        p_replayed = torch.softmax(z_replayed[:, :-1], dim=-1)
        weight = F.one_hot(target, vocab).double() - 0.5 * (p_native + p_replayed)
        log_p_native = torch.log_softmax(z_native[:, :-1], dim=-1).gather(-1, target.unsqueeze(-1))
        log_p_replayed = torch.log_softmax(z_replayed[:, :-1], dim=-1).gather(-1, target.unsqueeze(-1))
        exact = (log_p_native - log_p_replayed).squeeze(-1)[0]

        def g(v: Tensor) -> Tensor:
            return (v[..., :-1, :] * weight).sum(dim=-1)

        embed_t, attn_t, expert_t = g(parts[0])[0], g(parts[1])[:, 0], g(parts[2])[:, :, 0]
        norm_t, gap_t = g(parts[3])[0], g(gap)[0]
        remainder = exact - g(dz)[0]
        closure = float(
            (embed_t + attn_t.sum(dim=0) + expert_t.sum(dim=(0, 1)) + norm_t + gap_t + remainder - exact)
            .abs()
            .max()
        )
        if not closure < _CLOSURE_TOL:
            raise ValueError(f"target closure violated: {closure}")
        return Midpoint(embed_t, attn_t, expert_t, norm_t, gap_t, remainder, exact, closure, identity)
