import json
from pathlib import Path

import numpy as np
import numpy.typing as npt

_FIXTURES = Path(__file__).parent / "fixtures"


def _in_cone(target: int, position: int, direction: int) -> bool:
    """Membership of (target - position) * direction >= 2; direction +1 forward, -1 reverse."""
    return (target - position) * direction >= 2


def _passes(error: float, limit: float) -> bool:
    """Strict bound error < limit."""
    return error < limit


def test_cone() -> None:
    fixture = json.loads((_FIXTURES / "numerics.json").read_text(encoding="utf-8"))
    cases: list[list[int | None]] = fixture["cone_cases"]
    assert len(cases) == 6, f"{len(cases)} cone cases != 6"
    for lower, upper, position, direction, first in cases:
        assert lower is not None and upper is not None and position is not None and direction is not None
        label = f"bounds [{lower}, {upper}], position {position}, direction {direction:+d}"
        assert direction in (1, -1), f"{label}: direction is not +1 or -1"
        targets = np.arange(lower, upper + 1, dtype=np.int64)
        mask = np.array([_in_cone(int(t), position, direction) for t in targets], dtype=np.bool_)
        closed_form = (targets - position) * direction >= 2
        assert np.array_equal(mask, closed_form), f"{label}: membership differs from closed form"

        for identity_target in (position, position + direction):
            assert not _in_cone(identity_target, position, direction), (
                f"{label}: target {identity_target} at or adjacent to the position is in the cone"
            )

        members = targets[mask]
        if first is None:
            assert members.size == 0, f"{label}: cone is nonempty but no first effect is recorded"
            continue
        assert members.size > 0, f"{label}: first effect {first} recorded but cone is empty"
        _check_first(members, position, direction, first, label)

    reverse_targets = np.arange(1, 9, dtype=np.int64)
    reverse_members = reverse_targets[(reverse_targets - 6) * -1 >= 2]
    assert reverse_members.size > 1, "synthetic reverse case has a single valid target"
    _check_first(reverse_members, 6, -1, 4, "synthetic reverse case")


def _check_first(members: npt.NDArray[np.int64], position: int, direction: int, first: int, label: str) -> None:
    """first = position + 2 * direction is the extreme member nearest the position."""
    nearest = position + 2 * direction
    assert first == nearest, f"{label}: first effect {first} != {nearest}"
    assert _in_cone(nearest, position, direction), f"{label}: first legal target {nearest} not in cone"
    assert not _in_cone(nearest - direction, position, direction), f"{label}: target before {nearest} in cone"
    extreme = int(members.min()) if direction == 1 else int(members.max())
    assert extreme == first, f"{label}: nearest member {extreme} != {first}"


def test_attention_backend() -> None:
    fixture = json.loads((_FIXTURES / "numerics.json").read_text(encoding="utf-8"))
    attention: float = fixture["attention_delta"]
    scorer: float = fixture["scorer_reduction"]
    synthetic: float = fixture["synthetic_reduction"]
    assert attention == 7.82012939453125e-05, "recorded attention backend difference changed"
    assert scorer == 1.6690999700585962e-05, "recorded scorer reduction changed"
    assert synthetic == -8.600234468758572e-05, "recorded same-logits reduction changed"
    assert len({attention, scorer, synthetic}) == 3, "attention, scorer and same-logits differences are not distinct"


def test_summation_precision() -> None:
    fixture = json.loads((_FIXTURES / "numerics.json").read_text(encoding="utf-8"))
    first, second = fixture["sums"]
    exact = np.float64(first) - np.float64(second)
    assert float(exact) == fixture["synthetic_reduction"], (
        "float64 subtraction of the two sums differs from the recorded same-logits reduction"
    )
    assert fixture["scorer"]["sum"] == 0.0, "upstream scorer sum error is not exactly 0"
    assert fixture["scorer"]["mean"] == 2.0**-22, "upstream scorer mean error is not exactly 2**-22"


def test_closure() -> None:
    fixture = json.loads((_FIXTURES / "numerics.json").read_text(encoding="utf-8"))
    limits = fixture["strict_limits"]
    dla = fixture["dla"]
    assert dla["max_hidden_state_diff"] < limits["max_hidden_state_diff"], "hidden-state difference not below 1e-5"
    assert dla["max_abs_logit_diff"] < limits["max_abs_logit_diff"], "absolute logit difference not below 5e-5"
    assert dla["max_rel_logit_diff"] < limits["max_rel_logit_diff"], "relative logit difference not below 1e-5"

    rng = np.random.default_rng(0)
    states = np.cumsum(np.sort(rng.standard_normal(64)).astype(np.float64))
    steps = np.diff(states)
    residual = abs(float(np.add.reduce(steps)) - float(states[-1] - states[0]))
    assert residual < limits["telescoping"], f"telescoping residual {residual} not below {limits['telescoping']}"

    bound = float(limits["telescoping"])
    assert _passes(float(np.nextafter(bound, 0.0)), bound), "positive control: value just below the bound is rejected"
    assert not _passes(float(np.nextafter(bound, 1.0)), bound), "negative control: value just above the bound is accepted"
    assert not _passes(bound, bound), "negative control: value at the bound is accepted"
    perturbed = steps.copy()
    perturbed[0] += 1e-9
    broken = abs(float(np.add.reduce(perturbed)) - float(states[-1] - states[0]))
    assert not _passes(broken, bound), f"negative control: perturbed telescoping residual {broken} accepted"


def test_replay() -> None:
    fixture = json.loads((_FIXTURES / "numerics.json").read_text(encoding="utf-8"))
    replay = fixture["replay"]
    expected = {f"{d}/{m}" for d in ("fwd", "rev") for m in ("recompute_softmax", "flipped_only_donor_weights", "all_site_donor_weights")}
    assert set(replay) == expected, "replay entries differ from the six direction and mode pairs"
    for name, report in replay.items():
        assert report["max_abs_logit_diff"] == 0.0, f"{name}: logits are not bit-identical"
        assert report["max_abs_ll_diff"] == 0.0, f"{name}: log-likelihoods are not bit-identical"
        assert report["route_flips"] == 0, f"{name}: route flips are nonzero"
        assert report["passed"] is True, f"{name}: recorded replay did not pass"

    zeros = np.array(
        [[r["max_abs_logit_diff"], r["max_abs_ll_diff"]] for r in replay.values()], dtype=np.float64
    )
    canonical = np.zeros(zeros.shape, dtype=np.float64)
    assert zeros.tobytes() == canonical.tobytes(), "replay metrics are not bitwise canonical positive zero"

    assert fixture["hardware"] == "pending_hardware_verification", "hardware status is not pending_hardware_verification"
    assert fixture["capture_review"] == "pending", "scientific review status is not pending"

    tie = fixture["tie_case"]
    outcomes = np.asarray(tie["outcomes"], dtype=np.int64)
    scores = np.asarray(tie["scores"], dtype=np.float64)
    i, j = np.triu_indices(outcomes.size, k=1)
    comparable = outcomes[i] != outcomes[j]
    delta_outcome = np.sign(outcomes[j] - outcomes[i])
    delta_score = np.sign(scores[j] - scores[i])
    assert int(comparable.sum()) == tie["comparable"], "comparable pair count differs"
    assert int((comparable & (delta_outcome == delta_score) & (delta_score != 0)).sum()) == tie["correct"], "correct count differs"
    assert int((comparable & (delta_score == 0)).sum()) == tie["half"], "tied-score count differs"
    assert int((comparable & (delta_outcome == -delta_score) & (delta_score != 0)).sum()) == tie["wrong"], "wrong count differs"
