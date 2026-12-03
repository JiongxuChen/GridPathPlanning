"""Policy tests use synthetic predictions, never pretend to evaluate a model."""

import pytest

from gridpath.inference import Prediction
from gridpath.repair_first_action_v3.policy import repair_prefix
from gridpath.types import Grid


def grid(*, start=(0, 0), goal=(3, 3), obstacles=()):
    return Grid(4, 4, frozenset(obstacles), start, goal)


class Recorder:
    def __init__(self, text="down right", failure=None):
        self.calls = []
        self.output = Prediction(text, len(text.split()) + 1, failure)

    def __call__(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return self.output


def label(step, reason="obstacle_collision"):
    return f"invalid | step={step} | reason={reason}"


@pytest.mark.parametrize("variant", ["prefix", "grammar", "avoid"])
def test_valid_feedback_preserves_prediction_without_model(variant):
    original = Prediction("right down", 3)
    predict = Recorder()
    result, detail = repair_prefix(grid(), original, "valid", variant, predict)
    assert result == original
    assert detail["status"] == "valid_preserved"
    assert detail["model_calls"] == 0 and predict.calls == []
    assert not detail["constraint_triggered"]


@pytest.mark.parametrize("reason", ["obstacle_collision", "out_of_bounds"])
def test_ban_only_supplied_first_error_action_and_one_call(reason):
    predict = Recorder("down right down")
    original = Prediction("right right down", 4)
    result, detail = repair_prefix(grid(), original, label(2, reason), "avoid", predict)
    assert result.text == "right down right down"
    assert detail["prefix"] == ["right"]
    assert detail["claimed_step"] == 2
    assert detail["forbidden_first"] == "right" and detail["constraint_triggered"]
    assert detail["model_calls"] == len(predict.calls) == 1
    assert predict.calls[0][1] == {
        "constrained": True, "forbidden_first": "right", "max_actions": 71,
    }
    assert "Start ( 0 , 1 )" in predict.calls[0][0]


def test_variants_share_prompt_and_budget_but_change_only_constraints():
    calls = {}
    for variant in ("prefix", "grammar", "avoid"):
        predict = Recorder()
        repair_prefix(grid(), Prediction("right down", 3), label(2), variant, predict, 9)
        calls[variant] = predict.calls[0]
    assert len({prompt for prompt, _ in calls.values()}) == 1
    assert calls["prefix"][1] == {"constrained": False, "forbidden_first": None, "max_actions": 8}
    assert calls["grammar"][1] == {"constrained": True, "forbidden_first": None, "max_actions": 8}
    assert calls["avoid"][1] == {"constrained": True, "forbidden_first": "down", "max_actions": 8}


def test_wrong_early_feedback_is_not_corrected_using_geometry():
    # Actual collision is step 2 (right into (0, 2)), but V reports step 1.
    # The policy must obey that incorrect report, not query the executor.
    predict = Recorder()
    _, detail = repair_prefix(
        grid(obstacles=((0, 2),)), Prediction("right right down", 4),
        label(1), "avoid", predict,
    )
    assert detail["prefix"] == [] and detail["claimed_step"] == 1
    assert detail["forbidden_first"] == "right"
    assert "Start ( 0 , 0 )" in predict.calls[0][0]


def test_claimed_prefix_can_cross_obstacle_without_oracle_correction():
    # The claimed endpoint is usable although the claimed prefix hit an obstacle.
    predict = Recorder()
    _, detail = repair_prefix(
        grid(obstacles=((0, 1),)), Prediction("right right down", 4),
        label(3), "avoid", predict,
    )
    assert detail["prefix"] == ["right", "right"]
    assert detail["status"] == "prefix_regeneration"
    assert "Start ( 0 , 2 )" in predict.calls[0][0]


@pytest.mark.parametrize("variant", ["prefix", "grammar", "avoid"])
def test_empty_suffix_is_separate_and_does_not_count_as_neural_repair(variant):
    predict = Recorder()
    result, detail = repair_prefix(
        grid(goal=(0, 1)), Prediction("right down", 3), label(2), variant, predict,
    )
    assert result == Prediction("right", 0)
    assert detail["status"] == "empty_suffix_at_goal"
    assert detail["model_calls"] == 0 and predict.calls == []
    assert not detail["constraint_triggered"]


@pytest.mark.parametrize("feedback", ["", "invalid", label(0), label(1, "unknown"), "valid explanation"])
def test_malformed_feedback_is_preserved_and_reported(feedback):
    predict = Recorder()
    original = Prediction("right down", 3)
    result, detail = repair_prefix(grid(), original, feedback, "avoid", predict)
    assert result == original
    assert detail["status"] == "verification_format_failure"
    assert not predict.calls


def test_out_of_range_claim_does_not_invoke_model():
    predict = Recorder()
    _, detail = repair_prefix(grid(), Prediction("right", 2), label(3), "avoid", predict)
    assert detail["status"] == "prefix_step_out_of_range"
    assert detail["claimed_step"] == 3 and not predict.calls


def test_unknown_action_inside_claimed_prefix_does_not_invoke_model():
    predict = Recorder()
    _, detail = repair_prefix(grid(), Prediction("jump right", 3), label(2), "avoid", predict)
    assert detail["status"] == "prefix_unknown_action"
    assert not predict.calls


@pytest.mark.parametrize("obstacles,actions", [(((0, 1),), "right down"), ((), "left down")])
def test_unusable_claimed_endpoint_does_not_invoke_model(obstacles, actions):
    predict = Recorder()
    _, detail = repair_prefix(grid(obstacles=obstacles), Prediction(actions, 3), label(2), "avoid", predict)
    assert detail["status"] == "prefix_endpoint_unusable"
    assert not predict.calls


@pytest.mark.parametrize(
    "actions,feedback",
    [("right jump", label(2, "invalid_action_token")),
     ("right down", label(2, "invalid_action_token")),
     ("right down", label(2, "goal_not_reached")),
     ("right", label(2, "goal_not_reached")),
     ("right", label(2, "obstacle_collision")),
     ("jump", label(1, "obstacle_collision"))],
)
def test_other_diagnoses_or_absent_standard_action_do_not_trigger_ban(actions, feedback):
    predict = Recorder()
    _, detail = repair_prefix(grid(), Prediction(actions, 2), feedback, "avoid", predict)
    assert detail["status"] == "prefix_regeneration"
    assert detail["forbidden_first"] is None and not detail["constraint_triggered"]
    assert predict.calls[0][1]["constrained"] is True


def test_total_action_allowance_subtracts_claimed_prefix():
    predict = Recorder("down right")
    result, detail = repair_prefix(grid(), Prediction("right right", 3), label(2), "avoid", predict, 3)
    assert result.text == "right down right" and result.failure is None
    assert detail["remaining_actions"] == 2
    assert predict.calls[0][1]["max_actions"] == 2


def test_overlong_generated_suffix_is_not_silently_truncated():
    predict = Recorder("down right down")
    result, detail = repair_prefix(grid(), Prediction("right right", 3), label(2), "avoid", predict, 3)
    assert result.text == "right down right down"
    assert result.failure == detail["interface_failure"] == "action_limit"
    assert detail["model_calls"] == 1


def test_overlong_or_exhausted_prefix_is_an_interface_failure():
    for actions, step, expected in [
        ("right right right down", 4, "prefix_action_limit"),
        ("right right down", 3, "prefix_action_budget_exhausted"),
    ]:
        predict = Recorder()
        result, detail = repair_prefix(grid(), Prediction(actions, 5), label(step), "avoid", predict, 2)
        assert result.failure == "action_limit" and detail["status"] == expected
        assert detail["model_calls"] == 0 and not predict.calls


def test_exact_action_cap_can_still_end_with_empty_suffix():
    result, detail = repair_prefix(
        grid(goal=(0, 2)), Prediction("right right down", 4), label(3), "avoid", Recorder(), 2,
    )
    assert result == Prediction("right right", 0)
    assert detail["status"] == "empty_suffix_at_goal"


def test_prediction_interface_failure_survives_combination():
    predict = Recorder("down", failure="token_limit")
    result, detail = repair_prefix(grid(), Prediction("right down", 3), label(2), "avoid", predict)
    assert result.failure == detail["interface_failure"] == "token_limit"


def test_model_feedback_repair_does_not_call_executor_or_bfs(monkeypatch):
    import gridpath.bfs
    import gridpath.executor

    def forbidden(*args, **kwargs):
        raise AssertionError("Model-feedback repair must not query an oracle")

    monkeypatch.setattr(gridpath.executor, "execute", forbidden)
    monkeypatch.setattr(gridpath.bfs, "shortest_path", forbidden)
    result, detail = repair_prefix(
        grid(), Prediction("right right down", 4), label(2), "avoid", Recorder(),
    )
    assert result.text == "right down right"
    assert detail["model_calls"] == 1


@pytest.mark.parametrize("max_actions", [0, -1, True, 1.5])
def test_bad_budget_fails_loudly(max_actions):
    with pytest.raises(ValueError, match="max_actions"):
        repair_prefix(grid(), Prediction("right", 2), "valid", "prefix", Recorder(), max_actions)


def test_unknown_variant_fails_loudly():
    with pytest.raises(ValueError, match="Unknown repair variant"):
        repair_prefix(grid(), Prediction("right", 2), "valid", "other", Recorder())
