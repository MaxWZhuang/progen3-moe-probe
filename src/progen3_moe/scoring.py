from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int64
from torch import Tensor

from .model import Logits, Output, ProGen3
from .routing import Override
from .types import Direction

__all__ = ["Layout", "Score", "bidirectional", "glm_delta", "layout", "reference_ll", "score", "target_ll"]

_TARGETS: Final = "targets"
_BATCH: Final = "batch"
_CANONICAL_AXIS: Final = "canonical"
_PAD = 0
_BOS = 1
_EOS = 2
_BOS_GLM = 3
_ONE = 6
_TWO = 7
_RESIDUE_BASE = 8
_SENTINEL = 34
_CANONICAL = "ACDEFGHIKLMNPQRSTVWY"
_DIRECTIONS: tuple[Direction, Direction] = ("fwd", "rev")


@dataclass(frozen=True, slots=True)
class Layout:
    """Token ids, rotary positions, held-out token index and the query index predicting it."""

    ids: tuple[int, ...]
    positions: tuple[int, ...]
    token: int | None
    query: int | None

    def __post_init__(self) -> None:
        n = len(self.ids)
        if n == 0 or len(self.positions) != n:
            raise ValueError("ids and positions must be nonempty and of equal length")
        for index in (self.token, self.query):
            if index is not None and not 0 <= index < n:
                raise ValueError("token and query must index into ids")


@dataclass(frozen=True, slots=True, eq=False)
class Score:
    """Shifted-target `ll[t] = log p(ids[t+1] | prefix)` and their total.

    At query `q` predicting the held-out token, direct `ll[q]`, next `ll[q+1]` and tail `ll[q+2:]` sums.
    `output` holds the full per-layer trace only when the score was computed with `capture=True`.
    """

    ll: Float[Tensor, _TARGETS]
    total: float
    direct: float | None
    next_target: float | None
    tail: float | None
    output: Output | None = None

    def __post_init__(self) -> None:
        if self.ll.ndim != 1:
            raise ValueError("ll must be a vector")

    def require_output(self) -> Output:
        """Per-layer `Output` trace. Raises `ValueError` if no trace was captured."""
        if self.output is None:
            raise ValueError("score has no per-layer trace, recompute it with capture=True")
        return self.output

    def without_capture(self) -> Score:
        """Compact `Score` with `output=None` that shares `ll` and leaves the original untouched."""
        return replace(self, output=None)


def _residues(sequence: str) -> list[int]:
    if not sequence or not (sequence.isascii() and sequence.isalpha() and sequence.isupper()):
        raise ValueError("sequence must be nonempty and consist of letters A-Z")
    return [_RESIDUE_BASE + ord(c) - ord("A") for c in sequence]


def _offset(site: int, length: int) -> int:
    if type(site) is not int or not 1 <= site <= length:
        raise ValueError(f"site must be an int in [1, {length}]")
    return site - 1


def layout(sequence: str, direction: Direction, site: int | None = None, *, glm: bool = False) -> Layout:
    """Native layout for one-based natural `site`; the span layout keeps the held-out residue out of the prompt."""
    if direction not in _DIRECTIONS:
        raise ValueError("direction must be 'fwd' or 'rev'")
    residues = _residues(sequence)
    n = len(residues)
    offset = None if site is None else _offset(site, n)
    if direction == "rev":
        residues.reverse()
        head, tail = _TWO, _ONE
        offset = None if offset is None else n - 1 - offset
    else:
        head, tail = _ONE, _TWO
    if not glm:
        ids = (_BOS, head, *residues, tail, _EOS)
        token = None if offset is None else offset + 2
        return Layout(ids, tuple(range(len(ids))), token, None if token is None else token - 1)
    if offset is None:
        raise ValueError("span layout requires a site")
    sentinel = 2 + offset
    start = sentinel + 2
    end = start + n - 1 - offset
    ids = (_BOS_GLM, head, *residues[:offset], _SENTINEL, *residues[offset + 1 :], tail, _EOS, _SENTINEL)
    positions = (0, 1, *range(2, sentinel), sentinel, *range(start, end), end, end + 1, sentinel)
    return Layout(ids, positions, None, len(ids) - 1)


def target_ll(
    logits: Float[Tensor, "batch seq vocab"], ids: Int64[Tensor, "batch seq"]
) -> Float[Tensor, "batch targets"]:
    """`log p(ids[t+1] | prefix)` for all t in float64, trailing markers included."""
    if logits.ndim != 3 or ids.shape != logits.shape[:2] or ids.dtype != torch.int64 or ids.shape[1] < 2:
        raise ValueError("expected logits (batch, seq, vocab) and int64 ids (batch, seq) with seq >= 2")
    log_probs = torch.log_softmax(logits[:, :-1].to(torch.float64), dim=-1)
    return log_probs.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)


def reference_ll(
    logits: Float[Tensor, "batch seq vocab"], ids: Int64[Tensor, "batch seq"], *, mean: bool = False
) -> Float[Tensor, _BATCH]:
    """Negative float32 cross-entropy summed (or averaged) over shifted targets; padding targets are rejected."""
    if logits.ndim != 3 or ids.shape != logits.shape[:2] or ids.dtype != torch.int64 or ids.shape[1] < 2:
        raise ValueError("expected logits (batch, seq, vocab) and int64 ids (batch, seq) with seq >= 2")
    targets = ids[:, 1:]
    if bool((targets == _PAD).any()):
        raise ValueError("padding targets are not supported")
    shifted = logits[:, :-1].float()
    nll = F.cross_entropy(shifted.reshape(-1, shifted.shape[-1]), targets.reshape(-1), reduction="none")
    ll = -nll.view(targets.shape)
    return ll.mean(dim=-1) if mean else ll.sum(dim=-1)


def _batch(model: ProGen3, layouts: Sequence[Layout]) -> tuple[Int64[Tensor, "batch seq"], Int64[Tensor, "batch seq"]]:
    device = model.lm_head.weight.device
    ids = torch.tensor([lay.ids for lay in layouts], dtype=torch.int64, device=device)
    positions = torch.tensor([lay.positions for lay in layouts], dtype=torch.int64, device=device)
    return ids, positions


def score(
    model: ProGen3,
    sequence: str,
    direction: Direction,
    site: int | None = None,
    *,
    replay: Mapping[int, Override] | None = None,
    fixed_bucket_m: bool = True,
    fp32_router: bool = False,
    capture: bool = False,
) -> Score:
    """Split sum of ll into direct ll[q], next ll[q+1] and tail ll[q+2:] at the one-based `site`.

    Only `ll` and the scalar sums are kept unless `capture` is true, which also keeps the per-layer trace.
    """
    lay = layout(sequence, direction, site)
    with torch.inference_mode():
        ids, positions = _batch(model, [lay])
        out: Logits = model(
            ids,
            positions,
            fixed_bucket_m=fixed_bucket_m,
            fp32_router=fp32_router,
            replay=replay,
            capture=capture,
        )
        trace = out if isinstance(out, Output) else None
        if (trace is not None) != capture:
            raise RuntimeError(f"model returned {type(out).__name__} with capture={capture}")
        picked = target_ll(out.logits, ids)[0].detach()
        total = float(picked.sum().item())
        ll = picked.cpu()
        q = lay.query
        if q is None:
            return Score(ll, total, None, None, None, trace)
        return Score(
            ll,
            total,
            float(picked[q].item()),
            float(picked[q + 1].item()),
            float(picked[q + 2 :].sum().item()),
            trace,
        )


def bidirectional(model: ProGen3, sequences: Sequence[str], *, batch_size: int = 8) -> Float[Tensor, _BATCH]:
    """`0.5 * (ll_fwd + ll_rev)` per sequence, batched within equal-length buckets, input order kept."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive int")
    if not sequences:
        raise ValueError("sequences must be nonempty")
    totals = torch.zeros(2, len(sequences), dtype=torch.float64)
    with torch.inference_mode():
        for row, direction in enumerate(_DIRECTIONS):
            layouts = [layout(s, direction) for s in sequences]
            lengths = torch.tensor([len(lay.ids) for lay in layouts])
            for length in torch.unique(lengths).tolist():
                members = torch.nonzero(lengths == length).squeeze(-1)
                for chunk in torch.split(members, batch_size):
                    ids, positions = _batch(model, [layouts[i] for i in chunk.tolist()])
                    logits = model(ids, positions).logits
                    totals[row, chunk] = target_ll(logits, ids).sum(dim=-1).cpu()
    return 0.5 * (totals[0] + totals[1])


def glm_delta(model: ProGen3, wt: str, site: int, observed: str) -> float:
    """Mean over directions of log p(observed) - log p(wt) among the 20 residues at one-based `site`."""
    lays = [layout(wt, direction, site, glm=True) for direction in _DIRECTIONS]
    wt_residue = wt[site - 1]
    if len(observed) != 1 or observed not in _CANONICAL or wt_residue not in _CANONICAL:
        raise ValueError("observed and wild-type residues must be among the 20 canonical letters")
    columns = torch.tensor(
        [_RESIDUE_BASE + ord(c) - ord("A") for c in _CANONICAL], device=model.lm_head.weight.device
    )
    with torch.inference_mode():
        fwd, rev = (_glm_log_probs(model, lay, columns) for lay in lays)
    delta_fwd = fwd[_CANONICAL.index(observed)] - fwd[_CANONICAL.index(wt_residue)]
    delta_rev = rev[_CANONICAL.index(observed)] - rev[_CANONICAL.index(wt_residue)]
    return float((0.5 * (delta_fwd + delta_rev)).item())


def _glm_log_probs(model: ProGen3, lay: Layout, columns: Tensor) -> Float[Tensor, _CANONICAL_AXIS]:
    """Float64 log-softmax over the canonical columns at the query row of one singleton forward, on CPU."""
    if lay.query is None:
        raise ValueError("layout has no query index")
    ids, positions = _batch(model, [lay])
    row = model(ids, positions).logits[0, lay.query, columns]
    return torch.log_softmax(row.to(torch.float64), dim=-1).cpu()
