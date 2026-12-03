"""pathwise来源隔离、候选校准一致性与冻结输入身份。"""
from copy import deepcopy
from dataclasses import asdict
import math
import pytest

from gridpath.repair_iterative_after_multitask_pathwise_v3 import METHOD, VARIANTS
from gridpath.repair_iterative_after_multitask_pathwise_v3 import experiment, source, verifier, policy, predictor
from gridpath.pathwise_study_v3 import runtime as pathwise_runtime
from gridpath.verify_multitask_pathwise_v3 import calibration
from gridpath.training_config import read_json, write_json, digest, sha256, model_keys
from gridpath.types import Grid
from gridpath.data_schema import grid_to_dict
from gridpath.experiments.data import canonical_row
from gridpath.inference import Prediction, score_path


def test_pathwise_repair_fixed_budget_and_self_contained_protocol():
    r = experiment.recipe()
    assert r['new_training_updates'] == r['new_training_records'] == 0
    assert set(VARIANTS) == {'single3', 'single6', 'iterative3'}
    assert r['variants'] == {'single3': {'rounds':1,'candidates':3}, 'single6': {'rounds':1,'candidates':6}, 'iterative3': {'rounds':2,'candidates':3}}
    assert r['selectors'] == {'generated':'model_keep','controlled_repair':'model'}
    assert len(model_keys()) == 4
    assert policy.run_route.__module__ == 'gridpath.repair_iterative_after_multitask_pathwise_v3.policy'
    assert predictor.RepairPredictor.__module__ == 'gridpath.repair_iterative_after_multitask_pathwise_v3.predictor'


class Raw:
    def __init__(self, *_, **__):
        self.calls = 0; self.seconds = 0.
    def __call__(self, grid, candidate):
        self.calls += 1
        return Prediction('valid', 0), {'tags': [0, 4], 'probabilities': [
            [.6, .2, .1, .1, 0., 0.], [0., 0., 0., 0., .8, .2]],
            'executor_used': False, 'computed_state_in_input': False,
            'coordinate_predictions': [[0, 1], [0, 1]]}


@pytest.mark.parametrize('biases', [[-1.2, -.1, 0., -.4], [0., 0., 0., 0.]])
def test_candidate_decode_matches_pathwise_main_and_cache_is_weight_bound(tmp_path, monkeypatch, biases):
    monkeypatch.setattr(verifier, 'RawVerifier', Raw)
    grid = Grid(6, 6, frozenset(), (0, 0), (0, 1))
    v = verifier.Verifier(None, None, {}, biases, {'V': 'own-pathwise'}, cache=tmp_path)
    p, d = v(grid, 'right')
    raw, detail = Raw()(grid, 'right')
    expected = pathwise_runtime.prediction_for({'sample_id': 'fixture', 'probabilities': detail['probabilities'],
        'raw_detail': detail}, biases)
    assert asdict(p) == expected['prediction']
    assert d['tags'] == expected['detail']['tags']
    assert d['probabilities'] == expected['detail']['probabilities']
    assert d['executor_used'] is False and d['computed_state_in_input'] is False
    assert v(grid, 'right') == (p, d) and v.calls == 1 and v.hits == 1
    other = verifier.Verifier(None, None, {}, biases, {'V': 'another-network'}, cache=tmp_path)
    other(grid, 'right')
    assert other.calls == 1 and len(list(tmp_path.glob('*.json'))) == 2


def test_bad_raw_input_stays_interface_failure_without_calibration(monkeypatch):
    class Failure(Raw):
        def __call__(self, *args):
            return Prediction('', 0, 'verifier_source_limit_or_marker'), {'tags': []}
    monkeypatch.setattr(verifier, 'RawVerifier', Failure)
    v = verifier.Verifier(None, None, {}, [0.]*4, {'V': 'own'})
    p, d = v(Grid(6, 6, frozenset(), (0, 0), (0, 1)), 'oversized')
    assert p.failure == 'verifier_source_limit_or_marker' and d == {'tags': []}


@pytest.fixture
def frozen_source(tmp_path, monkeypatch):
    grid = Grid(6, 6, frozenset({(0, 1)}), (0, 0), (0, 2))
    reference = ['down', 'right', 'right', 'up']
    common = {**grid_to_dict(grid), 'reference_plan': reference, 'shortest_distance': 4, 'split': 'dev'}
    G = [canonical_row({**common, 'sample_id': f'g{i}', 'environment_id': f'eg{i}', 'task': 'GENERATE'}) for i in range(60)]
    V = []
    for i in range(140):
        plan = reference if i < 60 else [['right'], ['up'], ['jump'], ['down']][(i-60)//20]
        V.append(canonical_row({**common, 'sample_id': f'c{i}', 'environment_id': f'ec{i}',
            'candidate_plan': plan, 'task': 'VERIFY'}))
    R = [{**r, 'task': 'REPAIR'} for r in V if not r['is_valid']]
    records = []
    for panel, rows in [('C140', V), ('G60', G)]:
        for row in rows:
            r = canonical_row({**row, 'task': 'VERIFY', 'candidate_plan': reference}) if panel == 'G60' else row
            probabilities = []
            for j, label in enumerate(r['trace_labels']):
                end = j == len(r['trace_labels'])-1
                tag = (4 if end else 0) if label == -100 else label
                p = [0.]*6
                for k in ((4, 5) if end else (0, 1, 2, 3)):
                    p[k] = .01
                p[tag] = 1.-.01*(1 if end else 3)
                probabilities.append(p)
            tags, text = calibration.decode(probabilities, [0.]*4)
            records.append(dict(sample_id=r['sample_id'], panel=panel, row=r, target_text=r['target_text'],
                probabilities=probabilities, raw_detail={'tags': tags, 'probabilities': probabilities,
                    'executor_used': False, 'computed_state_in_input': False},
                source_case_sha256=digest(r['sample_id'])))
    identity = {'fingerprint': 'raw-source', 'source': {'V': 'own-V', 'V_files': {'model.safetensors': 'V-sha'}}}
    fitted = {'fingerprint': 'own-calibration', 'calibration': {'local': {'biases': [-.1, -.1, 0., -.1]}}}
    monkeypatch.setattr(source, 'ROOT', tmp_path)
    monkeypatch.setattr(source, 'MANIFEST', tmp_path/'manifest.json')
    write_json(source.MANIFEST, {})
    monkeypatch.setattr(source.pathwise, 'RESULTS', tmp_path/'pathwise-results')
    monkeypatch.setattr(source.pathwise, 'sources', lambda: {'frozen.py': 'same'})
    monkeypatch.setattr(source.runtime, 'raw_records', lambda *a: (records, identity))
    monkeypatch.setattr(source.runtime, 'load_calibration', lambda *a: fitted)
    monkeypatch.setattr(source.runtime, 'calibration_path', lambda *a: tmp_path/'calibration.json')
    write_json(tmp_path/'calibration.json', fitted)
    root = source.pathwise.RESULTS/'t5_base/dev/main'
    payload = dict(method=source.SOURCE, model='t5_base', variant='main', split='dev', tracker=True,
        calibrated=True, raw_identity='raw-source', raw_cases={r['sample_id']: r['source_case_sha256'] for r in records},
        calibration=fitted['fingerprint'], biases=fitted['calibration']['local']['biases'],
        sources=source.pathwise.sources(), dataset=sha256(source.MANIFEST))
    binding = {'fingerprint': digest(payload), **payload}
    write_json(root/'binding.json', binding)
    write_json(root/'summary.json', {**binding, 'count': 200})
    for r in records:
        p = pathwise_runtime.prediction_for(r, fitted['calibration']['local']['biases'])
        write_json(root/'cases'/f'{r["sample_id"]}.json', {'fingerprint': binding['fingerprint'],
            'panel': r['panel'], 'row_digest': digest(r['row']), **p})
    gpath = tmp_path/'G'
    write_json(gpath/'checkpoint.json', {'files': {'model.safetensors': 'G-sha'}})
    monkeypatch.setattr(source.baseline, 'completed_model', lambda *args: (
        {'max_plan_actions': 72}, gpath, {'fingerprint': 'own-G'}))
    base = tmp_path/'results/v3/t5_base/dev'
    write_json(base/'binding.json', {'G': 'own-G', 'G_files': {'model.safetensors': 'G-sha'}, 'dataset': sha256(source.MANIFEST)})
    for row in G:
        initial = Prediction(' '.join(reference), 5)
        result, scoring = score_path(row, initial, 72)
        write_json(base/'cases'/f'{row["sample_id"]}.json', {'row_digest': digest(row),
            'initial': asdict(initial), 'initial_scoring': scoring,
            'initial_success': result.success, 'executor_feedback': scoring['execution']['verification_label']})
    monkeypatch.setattr(source.pathwise.frozen, 'frozen_rows', lambda key: {
        'dev_generate': G, 'dev_verify': V, 'dev_repair_seeds': R}[key])
    return tmp_path, root, records


def test_initial_sources_use_same_G_and_shared_C_invalid80_without_other_repairs(frozen_source):
    tmp, root, records = frozen_source
    cfg, binding, _, G, R, cases, report = source.inputs('t5_base', 'dev', 'iterative3', {}, {})
    assert (len(G), len(R), len(cases)) == (60, 80, 140)
    assert report['fixed_verification']['self']['count'] == 140
    assert report['verification_all_candidates']['self']['count'] == 200
    assert binding['V'] == 'own-V' and binding['G'] == 'own-G'
    assert binding['source_variant'] == 'main' and binding['calibration'] == 'own-calibration'
    assert not any('repair_' in k or 'improvement_verify_multitask_v3' in k for k in binding['input_files'])
    # 未产生任何修复结果，也未修改已存在的main逐例。
    assert not (tmp/'results'/METHOD).exists()
    assert all(c['self_verification']['effective_label'] == c['executor_feedback'] for c in cases.values())


def test_tampered_main_case_is_rejected(frozen_source):
    _, root, _ = frozen_source
    path = root/'cases/c0.json'; saved = read_json(path)
    saved['prediction']['text'] = 'invalid | step=1 | reason=obstacle_collision'
    write_json(path, saved)
    with pytest.raises(ValueError, match='逐例解码'):
        source.main_binding('t5_base', 'dev')


def test_other_G_candidate_cannot_replace_original_path(frozen_source):
    tmp, _, _ = frozen_source
    path = tmp/'results/v3/t5_base/dev/cases/g0.json'; saved = read_json(path)
    saved['initial']['text'] = 'right'; write_json(path, saved)
    with pytest.raises(ValueError, match='首次生成'):
        source.inputs('t5_base', 'dev', 'single6', {}, {})


def test_tampered_initial_scoring_is_rejected(frozen_source):
    tmp, _, _ = frozen_source
    path = tmp/'results/v3/t5_base/dev/cases/g0.json'; saved = read_json(path)
    saved['initial_success'] = False; write_json(path, saved)
    with pytest.raises(ValueError, match='原始接口状态'):
        source.inputs('t5_base', 'dev', 'single3', {}, {})
