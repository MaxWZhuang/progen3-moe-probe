from __future__ import annotations

import math
from typing import cast
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from progen3_moe.model import Config, Logits, Output, ProGen3, _Step
from progen3_moe.scoring import (
    bidirectional,
    glm_delta,
    layout,
    reference_ll,
    score,
    target_ll,
)
from progen3_moe.types import Direction

_DIRECTIONS: tuple[Direction, Direction] = ("fwd", "rev")


def _tiny() -> ProGen3:
    model = ProGen3(Config(hidden_size=16, intermediate_size=32, layers=2, heads=2))
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)
    return model


def _logits(model: ProGen3, ids: tuple[int, ...], positions: tuple[int, ...]) -> torch.Tensor:
    with torch.no_grad():
        out: Logits = model(torch.tensor([ids]), torch.tensor([positions]))
    return out.logits


def _grouped_totals(model: ProGen3, sequences: list[str], groups: list[list[int]]) -> torch.Tensor:
    totals = torch.zeros(2, len(sequences), dtype=torch.float64)
    for row, direction in enumerate(_DIRECTIONS):
        for group in groups:
            lays = [layout(sequences[i], direction) for i in group]
            ids = torch.tensor([lay.ids for lay in lays])
            positions = torch.tensor([lay.positions for lay in lays])
            with torch.no_grad():
                out: Logits = model(ids, positions)
            totals[row, group] = target_ll(out.logits, ids).sum(dim=-1)
    return 0.5 * (totals[0] + totals[1])


def test_clm_layout_tokens() -> None:
    fwd = layout("ACD", "fwd", 2)
    assert fwd.ids == (1, 6, 8, 10, 11, 7, 2)
    assert fwd.positions == tuple(range(7))
    assert (fwd.token, fwd.query) == (3, 2)
    rev = layout("ACD", "rev", 1)
    assert rev.ids == (1, 7, 11, 10, 8, 6, 2)
    assert (rev.token, rev.query) == (4, 3)
    assert layout("ACD", "fwd").token is None


@pytest.mark.parametrize("direction", _DIRECTIONS)
def test_clm_boundaries_at_both_termini(direction: Direction) -> None:
    sequence = "ACDEF"
    for site in (1, 5):
        lay = layout(sequence, direction, site)
        assert lay.token is not None and lay.query == lay.token - 1
        natural = sequence[site - 1]
        assert lay.ids[lay.token] == 8 + ord(natural) - ord("A")
        assert 2 <= lay.token <= len(sequence) + 1


def test_span_layout_positions_and_reverse_mapping() -> None:
    fwd = layout("ACDE", "fwd", 2, glm=True)
    assert fwd.ids == (3, 6, 8, 34, 11, 12, 7, 2, 34)
    assert fwd.positions == (0, 1, 2, 3, 5, 6, 7, 8, 3)
    assert (fwd.token, fwd.query) == (None, 8)
    rev = layout("ACDE", "rev", 2, glm=True)
    assert rev.ids == (3, 7, 12, 11, 34, 8, 6, 2, 34)
    assert rev.positions == (0, 1, 2, 3, 4, 6, 7, 8, 4)


def test_span_layout_is_target_blind() -> None:
    for direction in _DIRECTIONS:
        a = layout("ACDEF", direction, 3, glm=True)
        b = layout("ACWEF", direction, 3, glm=True)
        assert a == b


def test_target_ll_uniform_closed_form() -> None:
    logits = torch.zeros(2, 6, 134)
    ids = torch.full((2, 6), 9, dtype=torch.int64)
    out = target_ll(logits, ids)
    assert out.dtype == torch.float64 and out.shape == (2, 5)
    expected = torch.full((2, 5), -torch.log(torch.tensor(134.0, dtype=torch.float64)).item(), dtype=torch.float64)
    assert torch.equal(out, expected)
    assert (out - (-math.log(134))).abs().max().item() < 1e-12


def test_target_ll_matches_manual_gather() -> None:
    gen = torch.Generator().manual_seed(3)
    logits = torch.randn(2, 7, 134, generator=gen)
    ids = torch.randint(8, 34, (2, 7), generator=gen)
    out = target_ll(logits, ids)
    rows = logits[:, :-1].double()
    picked = rows.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    assert (out - (picked - torch.logsumexp(rows, dim=-1))).abs().max().item() < 1e-12
    assert torch.equal(out, torch.log_softmax(rows, dim=-1).gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1))


def test_score_decomposition_identity() -> None:
    model = _tiny()
    result = score(model, "ACDEF", "fwd", 3, capture=True)
    lay = layout("ACDEF", "fwd", 3)
    assert result.ll.shape == (len("ACDEF") + 3,)
    assert result.ll.dtype == torch.float64 and not result.ll.requires_grad
    q = lay.query
    assert q is not None
    assert result.direct == result.ll[q].item()
    assert result.next_target == result.ll[q + 1].item()
    assert result.tail is not None
    assert result.tail == result.ll[q + 2 :].sum().item()
    assert result.total == result.ll.sum().item()
    regrouped = result.ll[:q].sum().item() + result.direct + result.next_target + result.tail
    assert abs(result.total - regrouped) < 1e-12
    ids = torch.tensor([lay.ids])
    expected = target_ll(_logits(model, lay.ids, lay.positions), ids)[0]
    assert torch.equal(result.ll, expected)
    assert result.require_output().logits.shape == (1, len(lay.ids), 134)


def test_score_without_site_has_no_split() -> None:
    result = score(_tiny(), "ACDEF", "rev")
    assert (result.direct, result.next_target, result.tail) == (None, None, None)
    assert result.total == result.ll.sum().item()


@pytest.mark.parametrize("site", [3, None])
@pytest.mark.parametrize("direction", _DIRECTIONS)
def test_score_capture_is_opt_in(direction: Direction, site: int | None) -> None:
    """Capture adds only the per-layer trace, with `ll` and every scalar unchanged bit for bit."""
    model = _tiny()
    lean = score(model, "ACDEF", direction, site)
    full = score(model, "ACDEF", direction, site, capture=True)
    scalars = (lean.total, lean.direct, lean.next_target, lean.tail)
    assert scalars == (full.total, full.direct, full.next_target, full.tail)
    assert torch.equal(lean.ll, full.ll) and lean.ll.dtype == full.ll.dtype == torch.float64

    assert lean.output is None
    with pytest.raises(ValueError, match="capture=True"):
        lean.require_output()
    trace = full.require_output()
    assert type(trace) is Output and trace is full.output
    assert trace.logits.shape == (1, len(layout("ACDEF", direction, site).ids), 134)

    ll = lean.ll
    assert ll.device.type == "cpu" and not ll.requires_grad and ll.grad_fn is None
    assert ll.untyped_storage().nbytes() == ll.numel() * ll.element_size()

    compact = full.without_capture()
    assert compact.output is None and full.output is trace
    assert compact.ll is full.ll
    assert (compact.total, compact.direct, compact.next_target, compact.tail) == scalars
    with pytest.raises(ValueError, match="capture=True"):
        compact.require_output()


def test_aggregate_scorers_skip_trace_construction() -> None:
    """Ordinary, batched and GLM scorers request logits only, so no layer step is ever built."""
    model = _tiny()
    with mock.patch("progen3_moe.model._Step", wraps=_Step) as step:
        score(model, "ACDEF", "fwd", 3)
        bidirectional(model, ["ACDEF", "GHIKLMN"], batch_size=2)
        glm_delta(model, "ACDEF", 3, "A")
        assert step.call_count == 0
        score(model, "ACDEF", "fwd", 3, capture=True)
        assert step.call_count == model.config.layers


def test_bidirectional_matches_scores_and_order() -> None:
    model = _tiny()
    sequences = ["ACDEF", "GHIKLMN", "PQRST", "VW", "YACDEFG"]
    singleton = torch.tensor(
        [0.5 * (score(model, s, "fwd").total + score(model, s, "rev").total) for s in sequences],
        dtype=torch.float64,
    )
    grouped = _grouped_totals(model, sequences, [[0, 2], [1, 4], [3]])
    for batch_size, expected in ((1, singleton), (2, grouped), (8, grouped)):
        out = bidirectional(model, sequences, batch_size=batch_size)
        assert out.dtype == torch.float64 and out.device.type == "cpu"
        assert torch.equal(out, expected)


def test_bidirectional_rejects_nonpositive_batch_size() -> None:
    with pytest.raises(ValueError):
        bidirectional(_tiny(), ["ACDEF"], batch_size=0)


def test_glm_delta_wild_type_is_zero() -> None:
    assert glm_delta(_tiny(), "ACDEF", 3, "D") == 0.0


def test_glm_delta_matches_manual_average() -> None:
    model = _tiny()
    canonical = "ACDEFGHIKLMNPQRSTVWY"
    columns = torch.tensor([8 + ord(c) - ord("A") for c in canonical])
    deltas = []
    for direction in _DIRECTIONS:
        lay = layout("ACDEF", direction, 3, glm=True)
        assert lay.query is not None
        row = _logits(model, lay.ids, lay.positions)[0, lay.query, columns].double()
        log_probs = torch.log_softmax(row, dim=-1)
        deltas.append(log_probs[canonical.index("W")] - log_probs[canonical.index("D")])
    expected = 0.5 * (deltas[0] + deltas[1]).item()
    assert glm_delta(model, "ACDEF", 3, "W") == expected


def test_reference_reduction_is_float32_and_independent() -> None:
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(2, 200, 134, generator=gen) * 4
    ids = torch.randint(8, 34, (2, 200), generator=gen)
    nll = F.cross_entropy(logits[:, :-1].reshape(-1, 134), ids[:, 1:].reshape(-1), reduction="none")
    ll = -nll.view(2, 199)
    ref = reference_ll(logits, ids)
    assert ref.dtype == torch.float32
    assert torch.equal(ref, ll.sum(dim=-1))
    assert torch.equal(reference_ll(logits, ids, mean=True), ll.mean(dim=-1))
    wide = target_ll(logits, ids).sum(dim=-1)
    assert not torch.equal(ref.double(), wide)


def test_invalid_inputs() -> None:
    model = _tiny()
    with pytest.raises(ValueError):
        layout("", "fwd")
    with pytest.raises(ValueError):
        layout("acd", "fwd")
    with pytest.raises(ValueError):
        layout("ACD", "fwd", 0)
    with pytest.raises(ValueError):
        layout("ACD", "rev", 4)
    with pytest.raises(ValueError):
        layout("ACD", cast(Direction, "up"), 1)
    with pytest.raises(ValueError):
        layout("ACD", "fwd", glm=True)
    with pytest.raises(ValueError):
        target_ll(torch.zeros(2, 5), torch.zeros(2, 5, dtype=torch.int64))
    with pytest.raises(ValueError):
        target_ll(torch.zeros(2, 5, 134), torch.zeros(2, 4, dtype=torch.int64))
    padded = torch.zeros(1, 4, dtype=torch.int64)
    with pytest.raises(ValueError):
        reference_ll(torch.zeros(1, 4, 134), padded)
    with pytest.raises(ValueError):
        bidirectional(model, [])
    with pytest.raises(ValueError):
        bidirectional(model, ["ACD"], batch_size=0)
    with pytest.raises(ValueError):
        glm_delta(model, "ACDEF", 3, "B")
    with pytest.raises(ValueError):
        glm_delta(model, "ACBEF", 3, "A")
