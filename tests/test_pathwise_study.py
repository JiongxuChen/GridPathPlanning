"""独立pathwise的2×2消融：同损失、输入边界、来源和开发隔离。"""
from copy import deepcopy
import math
import re

import pytest
import torch
from transformers import T5Config

from baseline.common.types import Grid
from baseline.common.data_schema import grid_to_dict
from baseline.common.training_config import read_json, write_json, digest, model_keys
from baseline.planning.protocol import aggregate
from improve_verify.pathwise_study import METHOD, VARIANTS
from improve_verify.pathwise_study import config, network, runtime, reporting, cli
from improve_verify.pathwise_tracker import objective, calibration
from improve_verify.tracker_components.training import state_check


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


class Tokenizer:
    pad_token_id = 0
    def __call__(self, text, **_):
        return {'input_ids': [30 if t == '<extra_id_0>' else 31 if t == '<extra_id_1>' else 5
            for t in re.findall(r'<extra_id_\d+>|\S+', text)]+[1]}
    def convert_tokens_to_ids(self, token):
        return 30 if token == '<extra_id_0>' else 31


def synthetic():
    grid = Grid(6, 6, frozenset({(0, 1)}), (0, 0), (0, 2))
    records = []
    for i in range(200):
        kind = 0 if i < 60 or 140 <= i < 182 else (i-60)//20+1 if i < 140 else 1
        labels = [[0, 4], [1, -100], [2, -100], [3, -100], [0, 5]][kind]
        tag = 0 if kind in (0, 4) else kind
        end = 5 if kind == 4 else 4
        probabilities = [[.05 if t < 4 else 0. for t in range(6)], [0., 0., 0., 0., .05, .05]]
        probabilities[0][tag] = .85
        probabilities[1][end] = .95
        if kind == 0 and i % 10 == 0:
            probabilities[0] = [.49, .50, .005, .005, 0., 0.]
        tags, text = calibration.decode(probabilities, [0.]*4)
        row = {**grid_to_dict(grid), 'sample_id': f's{i}', 'environment_id': f'e{i}',
            'candidate_plan': ['right'], 'trace_labels': labels, 'shortest_distance': 2,
            'target_text': 'valid' if kind == 0 else aggregate([tag, end], 1),
            'unchecked_endpoint_is_goal': False}
        records.append({'sample_id': row['sample_id'], 'environment_id': row['environment_id'],
            'split': 'dev', 'panel': 'C140' if i < 140 else 'G60', 'row': row, 'labels': labels,
            'target_text': row['target_text'], 'probabilities': probabilities,
            'raw_prediction': {'text': text, 'generated_tokens': 0, 'failure': None},
            'raw_detail': {'tags': tags, 'probabilities': probabilities,
                'coordinate_predictions': [[0, 1], [0, 1]],
                'continuous_coordinate_predictions': [[0., 1.], [0., 1.]],
                'executor_used': False, 'computed_state_in_input': False, 'tracker': False},
            'source_case_sha256': digest(i)})
    return records


def test_four_variants_are_exact_two_by_two_same_diagnostic_loss():
    assert {(v.tracker, v.calibrated) for v in VARIANTS.values()} == {(True, True), (True, False), (False, True), (False, False)}
    assert len({v.network for v in VARIANTS.values()}) == 2
    assert config.recipe()['diagnostic_loss'] == 'pathwise_equal_decision_and_hard_clean'
    assert network.diagnostic_loss is objective.diagnostic_loss
    assert config.recipe()['coordinate_auxiliary_weight'] == .5


@pytest.mark.parametrize('model', model_keys())
def test_all_models_new_training_directory_and_unchanged_budget(model):
    cfg = config.config_for(model)
    assert cfg['run_directory'] == f'checkpoints/{METHOD}/{model}/no_tracker/verify'
    assert cfg['auxiliary_weight'] == .5 and cfg['spatial_auxiliary_weight'] == 0
    assert cfg['max_updates'] == 750 and cfg['max_total_epochs'] == 3 and cfg['seed'] == 42
    assert cfg['train_generate']+cfg['train_verify'] == 4000
    assert all(p.is_file() for p in config.frozen.source_files())
    assert all('archive' not in p.relative_to(config.ROOT).parts for p in config.frozen.source_files())


def test_no_tracker_input_has_no_computed_states_rules_or_numeric_channels(monkeypatch):
    import baseline.common.executor
    import baseline.planning.protocol
    def forbidden(*_, **__):
        raise AssertionError('推理不得读取规则或真值')
    monkeypatch.setattr(baseline.common.executor, 'execute', forbidden)
    monkeypatch.setattr(baseline.planning.protocol, 'virtual_states', forbidden)
    monkeypatch.setattr(network, 'coordinate_targets', forbidden)
    grid = Grid(6, 6, frozenset({(0, 1)}), (0, 0), (0, 2))
    tok = Tokenizer()
    result = network.feature(tok, grid, ['right'], 2048)
    assert set(result) == {'input_ids', 'positions', 'kinds'}
    from improve_verify.tracker_components.features import feature as tracker_feature
    assert result == {k: v for k, v in tracker_feature(tok, grid, ['right'], 2048).items() if k in result}
    with pytest.raises(ValueError):
        network.feature(tok, grid, ['right'], 2)


def test_tiny_no_tracker_update_uses_pathwise_and_coordinate_gradients_and_roundtrips(tmp_path):
    grid = Grid(6, 6, frozenset({(0, 1)}), (0, 0), (0, 2))
    tok = Tokenizer()
    f = network.feature(tok, grid, 'right', 2048, [1, -100])
    net = network.MultitaskVerifier(T5Config(vocab_size=32, d_model=8, d_ff=16, d_kv=4,
        num_layers=1, num_heads=2, dropout_rate=0.))
    assert not any(any(s in name for s in ('transition', 'obstacle', 'boundary')) for name, _ in net.named_parameters())
    inputs, labels = network.collate([f], 0, 'cpu')
    output = net(**inputs)
    rows, cols = torch.tensor([f['row_labels']]), torch.tensor([f['col_labels']])
    total, parts = network.losses(output, labels, rows, cols)
    assert torch.allclose(parts['diagnostic_loss'], objective.diagnostic_loss(output['logits'], labels)[0])
    assert torch.allclose(total, parts['diagnostic_loss']+.5*parts['coordinate_loss'])
    before = {k: v.detach().clone() for k, v in net.named_parameters() if k.startswith('classifier.')}
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.)
    report = network.structured_update(net, opt, scheduler, [f], tok, config.config_for('t5_base'))
    assert math.isfinite(report['loss'])
    assert any(not torch.equal(before[k], v) for k, v in net.named_parameters() if k.startswith('classifier.row.'))
    assert any(not torch.equal(before[k], v) for k, v in net.named_parameters() if k.startswith('classifier.status.'))
    prediction, detail = network.Verifier(net, tok, config.config_for('t5_base'))(grid, 'right')
    assert detail['executor_used'] is False and detail['tracker'] is False
    assert len(detail['coordinate_predictions']) == 2
    net.save_pretrained(tmp_path)
    loaded = network.MultitaskVerifier.from_pretrained(tmp_path, local_files_only=True)
    assert network.Verifier(loaded, tok, config.config_for('t5_base'))(grid, 'right')[0] == prediction


def test_post_error_coordinate_and_primary_supervision_masks_are_preserved():
    grid = Grid(6, 6, frozenset({(0, 1)}), (0, 0), (0, 2))
    f = network.feature(Tokenizer(), grid, 'right down', 2048, [1, -100, -100])
    assert f['row_labels'][1:] == [-100, -100]
    cfg = {'max_updates': 750, 'evaluate_steps': [250, 500, 750]}
    state = {'global_step': 750, 'consumed_examples': 3000, 'evaluated_steps': [250, 500, 750]}
    state_check(state, {'reserved_examples': 3000, 'completed_updates': 750}, cfg, 1000)
    with pytest.raises(ValueError):
        state_check({**state, 'global_step': 751, 'consumed_examples': 3004},
                    {'reserved_examples': 3004, 'completed_updates': 751}, cfg, 1000)
    with pytest.raises(RuntimeError):
        state_check(state, {'reserved_examples': 3004, 'completed_updates': 750}, cfg, 1000)


def test_tracker_source_import_never_requests_other_multitask_network(monkeypatch):
    calls = []
    def raw(model, source, split):
        calls.append((model, source, split)); return [], {'fingerprint': 'own_tracker'}
    monkeypatch.setattr(runtime.frozen_runtime, 'raw_records', raw)
    assert runtime.raw_records('t5_base', 'tracker', 'dev')[1]['fingerprint'] == 'own_tracker'
    assert calls == [('t5_base', 'balanced', 'dev')]


def test_dev_calibration_is_network_specific_frozen_and_rejects_source_change(tmp_path, monkeypatch):
    rows = synthetic(); identity = {'source': {'V': 'no_tracker'}, 'fingerprint': 'dev'}
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'sources', lambda: {})
    monkeypatch.setattr(runtime, 'raw_records', lambda *args: (rows, identity))
    value = runtime.fit('t5_base', 'no_tracker')
    assert value == runtime.load_calibration('t5_base', 'no_tracker', identity)
    assert value['calibration']['local']['records'] == 200
    folds = value['calibration']['development_oof']['fold_reports']
    assert len(folds) == 5 and all(set(f['fit_ids']).isdisjoint(f['held_ids']) for f in folds)
    with pytest.raises(ValueError):
        runtime.load_calibration('t5_base', 'no_tracker', {'source': {'V': 'another_network'}})
    rows[0]['probabilities'][0] = [.7, .2, .05, .05, 0., 0.]
    with pytest.raises(ValueError):
        runtime.fit('t5_base', 'no_tracker')
    with pytest.raises(ValueError):
        runtime.load_calibration('t5_base', 'no_tracker', identity)


@pytest.mark.parametrize('split', ['test_id', 'test_ood'])
def test_test_labels_cannot_fit_four_biases(split):
    rows = synthetic(); rows[0]['split'] = split
    with pytest.raises(ValueError, match='开发'):
        calibration.fit(rows)


def test_zero_bias_needs_no_calibration_file_and_replays_raw_probabilities_exactly(tmp_path, monkeypatch):
    records = synthetic()
    monkeypatch.setattr(config, 'RESULTS', tmp_path)
    monkeypatch.setattr(config, 'MANIFEST', tmp_path/'manifest.json')
    write_json(config.MANIFEST, {})
    monkeypatch.setattr(config, 'sources', lambda: {})
    monkeypatch.setattr(runtime, 'raw_records', lambda *args: (records, {'fingerprint': 'raw'}))
    def forbidden(*_, **__):
        raise AssertionError('无校准不能读取或拟合开发偏置，也不能启动GPU')
    monkeypatch.setattr(runtime, 'load_calibration', forbidden)
    monkeypatch.setattr(config, 'require_device', forbidden)
    report = runtime.evaluate('t5_base', 'no_tracker_no_calibration', 'dev')
    assert report['calibration']['fit_records'] == 0
    assert report['state_diagnostics']['C140']['applicable'] is False
    assert report['coordinate_diagnostics']['C140']['missing_coordinate_prediction_count'] == 0
    saved = read_json(tmp_path/'t5_base/dev/no_tracker_no_calibration/cases/s0.json')
    assert saved['detail']['probabilities'] == records[0]['probabilities']
    assert saved['prediction'] == records[0]['raw_prediction']


def test_four_way_cpu_replay_complete_counts_and_only_internal_comparisons(tmp_path, monkeypatch):
    records = synthetic()
    monkeypatch.setattr(config, 'RESULTS', tmp_path)
    monkeypatch.setattr(config, 'MANIFEST', tmp_path/'manifest.json')
    write_json(config.MANIFEST, {})
    monkeypatch.setattr(config, 'sources', lambda: {})
    monkeypatch.setattr(config, 'verification_rows', lambda *args: ([{'row': r['row'], 'panel': r['panel']} for r in records], {}))
    monkeypatch.setattr(runtime, 'raw_records', lambda *args: (records, {'fingerprint': 'raw', 'source': {}}))
    fitted = {'fingerprint': 'fitted', 'calibration': {'local': {'biases': [.2, 0., 0., 0.]},
        'development_oof': {'records': 200}}}
    monkeypatch.setattr(runtime, 'load_calibration', lambda *args: fitted)
    for variant in VARIANTS:
        report = runtime.evaluate('t5_base', variant, 'dev')
        assert [report['panels'][p]['count'] for p in ('C140', 'G60', 'C_invalid80')] == [140, 60, 80]
        assert report['scope']['repair_candidates_used'] is False
    review = reporting.review(['t5_base'], list(VARIANTS), 'dev')
    assert review['verification_predictions_replayed'] == 800 and review['gpu_calls'] == 0
    summary = reporting.summarize(['t5_base'], list(VARIANTS), 'dev')
    assert summary['complete'] and len(summary['ablation_effects']['t5_base']) == 5
    assert not any('original' in k for k in summary['ablation_effects']['t5_base'])
    config.freeze_development(['t5_base'], list(VARIANTS))
    config.begin_tests(['t5_base'], list(VARIANTS))
    with pytest.raises(ValueError):
        config.begin_tests(['t5_base'], ['main'])


def test_summary_marks_unrun_ablations_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'RESULTS', tmp_path)
    summary = reporting.summarize(['t5_base'], list(VARIANTS), 'dev')
    assert not summary['complete']
    assert all(v['status'] == 'pending' for v in summary['models']['t5_base'].values())


def test_cli_rejects_test_training_and_duplicate_variants(monkeypatch):
    import sys
    for argv in (['train', '--split', 'test_id'], ['calibrate', '--split', 'test_ood'],
                 ['test', '--split', 'dev'], ['train', '--variants', 'main', 'main']):
        monkeypatch.setattr(sys, 'argv', ['entry', *argv])
        with pytest.raises(SystemExit) as error:
            cli.main()
        assert error.value.code == 2


@pytest.fixture(autouse=True)
def independent_unit_identity(monkeypatch,tmp_path):
    from baseline.common import provenance
    monkeypatch.setattr(provenance,'RECEIPT',tmp_path/'no_receipt.json')
