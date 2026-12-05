"""Single-call prefix repair driven only by the supplied verifier label.

The verifier's claimed prefix is accumulated mechanically.  This module never
executes it, searches for a suffix, or corrects a diagnosis using ground truth.
All three variants share the same prompt and stopping/length policy.
"""

from dataclasses import asdict, replace
from typing import Callable

from baseline.common.data_schema import grid_to_dict
from baseline.common.executor import normalize_actions
from baseline.common.inference import Prediction
from baseline.common.metrics import parse_verification_label
from baseline.common.prompts import render_generation
from baseline.common.types import ACTION_DELTAS, ErrorReason, Grid


VARIANTS = ("prefix", "grammar", "avoid")


def repair_prefix(
    grid: Grid,
    original: Prediction,
    feedback: str,
    variant: str,
    predict: Callable,
    max_actions: int = 72,
) -> tuple[Prediction, dict]:
    """Preserve the claimed prefix and request at most one neural suffix.

    ``predict`` receives a generation prompt plus keyword-only ``constrained``,
    ``forbidden_first`` and the remaining full-path ``max_actions`` allowance.
    ``avoid`` bans one *complete action* only when a collision/out-of-bounds
    diagnosis points to a standard action present in the original sequence.
    ``grammar`` uses the same lexical constraint without that ban; ``prefix``
    leaves decoding unconstrained.  No feedback source is inferred here: the
    caller must record whether it supplied model or executor feedback.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown repair variant: {variant}")
    if type(max_actions) is not int or max_actions < 1:
        raise ValueError("max_actions must be a positive integer")

    actions = normalize_actions(original.text)
    parsed = parse_verification_label(feedback)
    detail = {
        "variant": variant,
        "feedback": feedback,
        "model_calls": 0,
        "constrained": variant != "prefix",
        "forbidden_first": None,
        "constraint_triggered": False,
        "claimed_step": None,
        "prefix": [],
        "max_actions": max_actions,
    }

    def unchanged(status: str, failure: str | None = None):
        # Length/interface failures are reported, never treated as diagnoses.
        failure = original.failure or failure
        if len(actions) > max_actions:
            failure = failure or "action_limit"
        output = replace(original, failure=failure)
        return output, {**detail, "status": status, "interface_failure": failure}

    if parsed is None:
        return unchanged("verification_format_failure")
    if parsed.valid:
        return unchanged("valid_preserved")

    step = parsed.step
    detail.update(claimed_step=step, reason=parsed.reason.value)
    if not 1 <= step <= len(actions) + 1:
        return unchanged("prefix_step_out_of_range")

    prefix = actions[: step - 1]
    detail["prefix"] = list(prefix)
    detail["remaining_actions"] = max_actions - len(prefix)
    if len(prefix) > max_actions:
        return unchanged("prefix_action_limit", "action_limit")

    position = grid.start
    for action in prefix:
        if action not in ACTION_DELTAS:
            return unchanged("prefix_unknown_action")
        dr, dc = ACTION_DELTAS[action]
        position = (position[0] + dr, position[1] + dc)

    # Grid validates serializable endpoints only; it does not check the path
    # taken to reach this claimed position or find the true first error.
    try:
        subgrid = Grid(grid.rows, grid.cols, grid.obstacles, position, grid.goal)
    except ValueError:
        return unchanged("prefix_endpoint_unusable")
    detail["subproblem"] = grid_to_dict(subgrid)
    if position == grid.goal:
        return Prediction(" ".join(prefix), 0), {
            **detail,
            "status": "empty_suffix_at_goal",
            "interface_failure": None,
        }
    if detail["remaining_actions"] == 0:
        return unchanged("prefix_action_budget_exhausted", "action_limit")

    if (
        variant == "avoid"
        and parsed.reason in (ErrorReason.OBSTACLE_COLLISION, ErrorReason.OUT_OF_BOUNDS)
        and step <= len(actions)
        and actions[step - 1] in ACTION_DELTAS
    ):
        detail["forbidden_first"] = actions[step - 1]
        detail["constraint_triggered"] = True

    prompt = render_generation(subgrid)
    suffix = predict(
        prompt,
        constrained=detail["constrained"],
        forbidden_first=detail["forbidden_first"],
        max_actions=detail["remaining_actions"],
    )
    combined = (*prefix, *normalize_actions(suffix.text))
    failure = suffix.failure
    if len(combined) > max_actions:
        failure = failure or "action_limit"
    output = Prediction(" ".join(combined), suffix.generated_tokens, failure)
    return output, {
        **detail,
        "status": "prefix_regeneration",
        "model_calls": 1,
        "prompt": prompt,
        "suffix": asdict(suffix),
        "interface_failure": failure,
    }
