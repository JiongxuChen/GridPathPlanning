"""CPU policy contracts: independent exploration/incumbent and strict six-slot budget."""

from dataclasses import asdict

import pytest

from gridpath.data_schema import grid_to_dict
from gridpath.executor import execute
from gridpath.inference import Prediction, score_path
from gridpath.repair_candidaterank_after_multitask_v3.selection import choose
from gridpath.repair_iterative_after_multitask_pathwise_v3 import experiment
from gridpath.repair_iterative_after_multitask_pathwise_v3 import policy
from gridpath.types import Grid


GRID = Grid(4, 4, frozenset(), (1, 0), (1, 2))
INITIAL = asdict(Prediction('left', 2))
INITIAL_LABEL = 'invalid | step=1 | reason=out_of_bounds'


def evidence(label, score=.1, available=True):
    return {
        'prediction': asdict(Prediction(label, 0)),
        'effective_label': label,
        'detail': {'probabilities': [
            [score, 1-score, 0., 0., 0., 0.],
            [0., 0., 0., 0., score, 1-score],
        ] if available else []},
    }


def verify_value(label, score=.8, available=True):
    value = evidence(label, score, available)
    return Prediction(**value['prediction']), value['detail']


def forbidden_executor(*args):
    raise AssertionError('self route must not ask the executor for feedback')


def run(predict, verify, *, strategy='grammar', variant='iterative3',
        feedback='self', executor=forbidden_executor, selector='model_keep',
        initial=INITIAL, initial_label=INITIAL_LABEL):
    return policy.run_route(
        GRID, initial, evidence(initial_label), INITIAL_LABEL,
        selector, strategy, feedback, variant, predict, verify, executor,
    )


@pytest.mark.parametrize('strategy', ['grammar', 'hard'])
def test_invalid_working_candidate_advances_while_incumbent_is_protected(strategy):
    calls, verified = [], []

    def predict(prompt, **options):
        calls.append((prompt, options))
        texts = ['down', 'right', 'down down'] if len(calls) == 1 else [
            'right right up', 'up right right', 'right up right',
        ]
        return [Prediction(text, len(text.split()) + 1) for text in texts]

    def verify(grid, text):
        assert grid == GRID
        verified.append(text)
        if text in ('down', 'right', 'down down'):
            score = {'down': .4, 'right': .3, 'down down': .2}[text]
            return verify_value('invalid | step=2 | reason=goal_not_reached', score)
        return verify_value('valid', .9 if text == 'down right right up' else .8)

    result = run(predict, verify, strategy=strategy)
    assert len(calls) == 2
    assert all(options['num_candidates'] == 3 for _, options in calls)
    assert len(result['candidates']) == 6
    first, second = result['rounds']
    assert first['final_index'] is None and first['final_prediction'] == INITIAL
    assert first['working_index'] == 0
    assert second['input_prediction']['text'] == 'down'
    assert second['feedback'] == 'invalid | step=2 | reason=goal_not_reached'
    assert second['detail']['prefix'] == ['down']
    assert result['prediction']['text'] == 'down right right up'
    assert result['final_index'] == 3
    assert result['detail']['selected_round'] == 2
    assert execute(GRID, result['prediction']['text']).success
    assert verified == [candidate['prediction']['text'] for candidate in result['candidates']]
    assert result['detail']['model_calls'] == 2
    assert result['detail']['logical_candidate_verify_calls'] == 6


def test_executor_second_round_diagnoses_the_new_working_path():
    calls, executor_inputs = [], []

    def predict(prompt, **options):
        calls.append(options)
        return [Prediction(text, 2) for text in (
            ['down', 'right', 'down down'] if len(calls) == 1 else
            ['right right up', 'up right right', 'right up right']
        )]

    def verify(grid, text):
        if text == 'down':
            # This deliberately disagrees with the true next error. Executor
            # feedback must re-evaluate this new path instead of reusing V.
            return verify_value('invalid | step=1 | reason=obstacle_collision', .4)
        if text in ('right', 'down down'):
            return verify_value('invalid | step=1 | reason=out_of_bounds', .2)
        return verify_value('valid', .9)

    def executor(prediction):
        executor_inputs.append(prediction.text)
        return execute(GRID, prediction.text).verification_label

    result = run(predict, verify, feedback='executor', executor=executor)
    assert executor_inputs == ['down']
    assert result['rounds'][1]['feedback'] == 'invalid | step=2 | reason=goal_not_reached'
    assert result['rounds'][1]['detail']['prefix'] == ['down']
    assert execute(GRID, result['prediction']['text']).success
    assert len(result['candidates']) == 6


def test_repeated_paths_stop_without_resampling_or_a_second_call():
    requests = []

    def predict(prompt, **options):
        requests.append(options)
        return [Prediction('left', 2)] * 3

    result = run(predict, lambda grid, text: verify_value(INITIAL_LABEL, .4))
    assert len(requests) == 1
    assert len(result['candidates']) == 3
    assert len(result['rounds']) == 1
    assert result['rounds'][0]['new_path_count'] == 0
    assert result['rounds'][0]['working_index'] is None
    assert result['stop_reason'] == 'no_new_usable_candidate'
    assert result['prediction'] == INITIAL


def test_candidates_without_scores_are_not_treated_as_usable():
    requests, verified = [], []

    def predict(prompt, **options):
        requests.append(options)
        return [Prediction(text, 2) for text in ('down', 'right', 'up')]

    def verify(grid, text):
        verified.append(text)
        return verify_value('valid', available=False)

    result = run(predict, verify)
    assert len(requests) == 1 and len(verified) == 3
    assert result['final_index'] is None
    assert result['prediction'] == INITIAL
    assert result['stop_reason'] == 'no_new_usable_candidate'


def test_empty_suffix_is_verified_without_calling_generation():
    initial = asdict(Prediction('right right left', 4))
    verified = []

    def no_generation(*args, **kwargs):
        raise AssertionError('prefix already at goal must not call G')

    def verify(grid, text):
        verified.append(text)
        return verify_value('valid', .9)

    result = run(
        no_generation, verify, initial=initial,
        initial_label='invalid | step=3 | reason=obstacle_collision',
    )
    assert verified == ['right right']
    assert result['prediction']['text'] == 'right right'
    assert result['detail']['model_calls'] == 0
    assert result['detail']['logical_candidate_verify_calls'] == 1
    assert result['detail']['status'] == 'empty_suffix_at_goal'
    assert result['candidates'][0]['origin'] == 'empty_suffix'


def test_single6_uses_one_generation_call_and_never_enters_second_round():
    requests = []

    def predict(prompt, **options):
        requests.append(options)
        assert options['num_candidates'] == 6
        return [Prediction('right right', 3)] * 6

    result = run(predict, lambda grid, text: verify_value('valid', .9), variant='single6')
    assert len(requests) == 1
    assert len(result['rounds']) == 1 and len(result['candidates']) == 6
    assert result['detail']['model_calls'] == 1
    assert result['detail']['logical_candidate_verify_calls'] == 6
    assert result['prediction']['text'] == 'right right'


def test_high_score_invalid_candidates_never_replace_g_incumbent():
    rounds = []

    def predict(prompt, **options):
        rounds.append(options)
        texts = ['down', 'right', 'down down'] if len(rounds) == 1 else ['right', 'up', 'right right']
        return [Prediction(text, 2) for text in texts]

    def verify(grid, text):
        return verify_value('invalid | step=2 | reason=goal_not_reached', .9)

    result = run(predict, verify)
    assert len(result['candidates']) == 6
    assert result['final_index'] is None
    assert result['prediction'] == INITIAL
    assert all(item['final_prediction'] == INITIAL for item in result['rounds'])


def test_build_case_adds_truth_only_after_model_decisions(monkeypatch):
    original_choose, decisions = policy.choose, []

    def guarded_choose(candidates, original, keep_original):
        assert all('success' not in item and 'scoring' not in item and 'feasible' not in item
                   for item in candidates)
        decisions.append(tuple(item['prediction']['text'] for item in candidates))
        return original_choose(candidates, original, keep_original)

    monkeypatch.setattr(policy, 'choose', guarded_choose)
    row = {
        'sample_id': 'fixture', 'task': 'GENERATE', **grid_to_dict(GRID),
        'reference_plan': ['right', 'right'], 'shortest_distance': 2,
    }
    result, scoring = score_path(row, Prediction(**INITIAL), 72)
    source = {
        'initial': INITIAL, 'self_verification': evidence(INITIAL_LABEL),
        'executor_feedback': INITIAL_LABEL, 'initial_scoring': scoring,
        'initial_success': result.success, 'outcomes': {},
    }

    def predict(prompt, **options):
        return [Prediction(text, 2) for text in ['up', 'right right', 'down', 'right', 'down down', 'up up']]

    def verify(grid, text):
        # Highest confidence is deliberately wrong in ground truth. A selector
        # that looked at offline scoring would pick the second candidate.
        return verify_value('valid', .99 if text == 'up' else .8)

    case = experiment.build_case(row, source, 'single6', predict, verify)
    assert len(decisions) == 8
    assert all(route['prediction']['text'] == 'up' and not route['success']
               for route in case['routes'].values())
    assert all(route['candidates'][1]['success'] for route in case['routes'].values())
    contaminated = case['routes']['self_grammar']['candidates']
    with pytest.raises(ValueError, match='真值'):
        choose(contaminated, source['self_verification'], True)
