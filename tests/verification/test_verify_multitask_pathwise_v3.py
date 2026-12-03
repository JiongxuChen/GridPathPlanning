"""路径级验证的CPU检查：目标、首错屏蔽、开发隔离及只读对照。"""
import math
import re
from copy import deepcopy

import pytest
import torch
from transformers import T5Config

from gridpath.types import Grid
from gridpath.data_schema import grid_to_dict
from gridpath.training_config import digest, read_json, model_keys
from gridpath.planning.protocol import aggregate
from gridpath.verify_multitask_tracker.model import TrackerVerifier
from gridpath.verify_multitask_tracker import features
from gridpath.verify_multitask_tracker.training import state_check
from gridpath.verify_multitask_pathwise_v3 import METHOD, VARIANTS
from gridpath.verify_multitask_pathwise_v3 import config, objective, calibration, runtime, reporting


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def probabilities(values):
    return torch.tensor(values, dtype=torch.float64).softmax(-1).tolist()


def synthetic(count=200):
    records = []
    for i in range(count):
        kind = (0 if i<60 else (i-60)//20+1 if i<140 else (i-140)%5) if count==200 else i%5
        labels = [[0, 4], [1, -100], [2, -100], [3, -100], [0, 5]][kind]
        tags = [0 if t == -100 else t for t in labels]; tags[-1] = 5 if kind==4 else 4
        logits = [[-2.]*6 for _ in range(2)]
        for step, tag in enumerate(tags):
            logits[step][tag] = 2.
        # 每十条一条有效路径有弱假碰撞，用于检查判别。
        if kind == 0 and i % 10 == 0:
            logits[0][1] = 2.2
        p = probabilities(logits)
        target = 'valid' if kind==0 else aggregate(tags, 1)
        records.append({'sample_id': f'sample{i}', 'environment_id': f'env{i}', 'split': 'dev',
                        'panel': 'C140' if i < 140 else 'G60', 'labels': labels,
                        'target_text': target, 'probabilities': p})
    return records


def test_decisive_valid_invalid_equal_weight_and_old_objective_unchanged():
    logits = torch.zeros(1, 1, 6)
    valid = objective.diagnostic_loss(logits, torch.tensor([[4]]), 0)[0]
    invalid = objective.diagnostic_loss(logits, torch.tensor([[1]]), 0)[0]
    assert torch.allclose(valid, invalid)
    assert valid.item() == pytest.approx(.5*math.log(6))
    from gridpath.planning.model import path_loss
    assert path_loss(logits, torch.tensor([[1]])).item() / path_loss(logits, torch.tensor([[4]])).item() == pytest.approx(4.)


def test_hard_clean_penalty_selects_worst_and_masks_post_error():
    logits = torch.zeros(1, 5, 6, requires_grad=True)
    with torch.no_grad():
        logits[0, 0, 1] = -.8
        logits[0, 1, 2] = 1.5
        logits[0, 4, 3] = 99.  # 首错后，不能进入任何诊断项。
    labels = torch.tensor([[0, 0, 1, -100, -100]])
    total, parts = objective.diagnostic_loss(logits, labels)
    assert parts['hard_clean_loss'].item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(1.5)).item())
    parts['hard_clean_loss'].backward(retain_graph=True)
    assert logits.grad[0, 1, 2] > 0
    assert logits.grad[0, 0].abs().sum() == 0
    logits.grad.zero_(); total.backward()
    assert logits.grad[0, 3:].abs().sum() == 0


def test_valid_end_is_clean_and_first_step_error_has_no_fake_prefix():
    scores = torch.zeros(1, 2, 6, requires_grad=True)
    with torch.no_grad(): scores[0, 1, 5] = 3.
    _, parts = objective.diagnostic_loss(scores, torch.tensor([[0, 4]]))
    assert parts['hard_clean_loss'].item() == pytest.approx(torch.nn.functional.softplus(torch.tensor(3.)).item())
    _, invalid = objective.diagnostic_loss(scores, torch.tensor([[1, -100]]))
    assert invalid['hard_clean_loss'] == 0 and invalid['prefix_ce'] == 0


@pytest.mark.parametrize('labels', [[-100, -100], [0, 0], [1, 4], [-100, 4]])
def test_malformed_or_post_error_supervision_rejected(labels):
    with pytest.raises(ValueError):
        objective.diagnostic_loss(torch.zeros(1, 2, 6), torch.tensor([labels]))


class Tokenizer:
    pad_token_id = 0
    def __call__(self, text, **_):
        return {'input_ids': [30 if t=='<extra_id_0>' else 31 if t=='<extra_id_1>' else 5
                             for t in re.findall(r'<extra_id_\d+>|\S+', text)] + [1]}
    def convert_tokens_to_ids(self, token):
        return 30 if token=='<extra_id_0>' else 31


def test_cpu_update_retains_coordinate_and_spatial_learning_without_prompt_facts(monkeypatch):
    import gridpath.executor
    import gridpath.planning.protocol
    grid = Grid(6, 6, frozenset({(0, 1)}), (0, 0), (0, 2))
    tok = Tokenizer()
    train = features.feature(tok, grid, 'right', 2048, [1, -100])
    model = TrackerVerifier(T5Config(vocab_size=32, d_model=8, d_ff=16, d_kv=4,
                                     num_layers=1, num_heads=2, dropout_rate=0.))
    assert model.classifier.transition.weight.abs().sum() == 0
    inputs, labels, targets = features.collate([train], 0, 'cpu')
    total, parts = objective.losses(model(**inputs), labels, targets, config.config_for('t5_base'))
    assert torch.allclose(total, parts['diagnostic_loss']+.5*parts['coordinate_loss']
                          +.25*(parts['obstacle_loss']+parts['boundary_loss']))
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _:1.)
    report = objective.structured_update(model, opt, scheduler, [train], tok, config.config_for('t5_base'))
    assert math.isfinite(report['loss']) and model.classifier.transition.weight.abs().sum()>0
    def forbidden(*_): raise AssertionError('推理不得获取规则状态或真值')
    monkeypatch.setattr(gridpath.executor, 'execute', forbidden)
    monkeypatch.setattr(gridpath.planning.protocol, 'virtual_states', forbidden)
    monkeypatch.setattr(features, 'coordinate_targets', forbidden)
    plain = features.feature(tok, grid, 'right', 2048)
    assert not any(k in plain for k in targets)
    assert set(plain)=={'input_ids','positions','kinds','action_ids','start','goal','obstacles'}


def test_three_pass_reservation_limits():
    cfg = {'max_updates':750, 'evaluate_steps':[250,500,750]}
    state = {'global_step':750,'consumed_examples':3000,'evaluated_steps':[250,500,750]}
    state_check(state, {'reserved_examples':3000,'completed_updates':750}, cfg, 1000)
    with pytest.raises(ValueError):
        state_check({**state,'global_step':751,'consumed_examples':3004},
                    {'reserved_examples':3004,'completed_updates':751}, cfg, 1000)
    with pytest.raises(RuntimeError):
        state_check(state, {'reserved_examples':3004,'completed_updates':750}, cfg, 1000)


@pytest.mark.parametrize('model', model_keys())
def test_all_model_interfaces_isolated_directories_and_fixed_budget(model):
    cfg = config.config_for(model)
    assert METHOD in cfg['run_directory']
    assert cfg['max_updates']==750 and cfg['max_total_epochs']==3
    assert cfg['auxiliary_weight']==.5 and cfg['spatial_auxiliary_weight']==.5
    assert cfg['train_generate']+cfg['train_verify']==4000 and cfg['seed']==42
    from gridpath.verify_multitask_tracker.config import source_files
    assert not any('pathwise' in str(p) for p in source_files())


def test_four_bias_decode_keeps_earliest_model_error_and_end_masks():
    p = probabilities([[0., .2, -10., -10., -100., -100.],
                       [0., -10., 2., -10., -100., -100.],
                       [-100., -100., -100., -100., 0., .8]])
    tags, text = calibration.decode(p, [0.]*4)
    assert tags==[1,2,5] and 'step=1' in text
    assert calibration.decode([[0.,0.,0.,0.,.9,.1]], [0.]*4)[1]=='valid'
    local = calibration.calibrated_probabilities(p, [0.]*4)
    assert [max(range(6), key=lambda j:x[j]) for x in local]==tags
    assert all(sum(x)==pytest.approx(1.) for x in local)


@pytest.mark.parametrize('split', ['test_id', 'test_ood'])
def test_test_records_cannot_fit_calibration(split):
    rows = synthetic(10); rows[0]['split'] = split
    with pytest.raises(ValueError, match='开发'):
        calibration.fit(rows)


def test_full_fit_strict_record_budget_and_five_fold_no_label_leakage():
    rows = synthetic()
    fitted = calibration.fit(rows)
    folds = fitted['development_oof']['fold_reports']
    assert fitted['local']['records']==200 and set(fitted)=={'local','development_oof'}
    held = []
    for fold in folds:
        assert not set(fold['fit_ids']) & set(fold['held_ids'])
        assert fold['fit_count']+fold['held_count']==200
        held += fold['held_ids']
    assert len(held)==len(set(held))==200
    assert fitted==calibration.fit(deepcopy(rows))
    with pytest.raises(ValueError): calibration.fit(rows[:-1])
    with pytest.raises(ValueError): calibration.fit(rows+rows[:1])


def test_frozen_files_cannot_be_replaced(tmp_path):
    path = tmp_path/'binding.json'
    config.write_frozen(path, {'key':1})
    before = path.stat().st_mtime_ns
    config.write_frozen(path, {'key':1})
    assert path.stat().st_mtime_ns==before
    with pytest.raises(ValueError): config.write_frozen(path, {'key':2})


def test_original_import_reads_only_200_initial_candidates_and_keeps_sources_unchanged(tmp_path, monkeypatch):
    from gridpath.training_config import write_json, sha256
    records = synthetic()
    rows = []; hashes = {}
    base = tmp_path/f'results/{runtime.ORIGINAL}/t5_base/dev'
    for r in records:
        row = {'sample_id':r['sample_id'], 'environment_id':r['environment_id'], 'candidate_plan':['right'],
               'trace_labels':r['labels'], 'target_text':r['target_text']}
        tags, text = calibration.decode(r['probabilities'], [0.]*4)
        detail = {'tags':tags, 'probabilities':r['probabilities'], 'computed_state_in_input':False, 'executor_used':False}
        old = {'sample_id':r['sample_id'], 'row_digest':digest(row), 'initial':{'text':'right'},
               'self_verification':{'prediction':{'text':text, 'generated_tokens':0, 'failure':None}, 'detail':detail}}
        path = base/('verification_cases' if r['panel']=='C140' else 'cases')/f'{r["sample_id"]}.json'
        write_json(path, old); hashes[path] = sha256(path)
        rows.append({'row':row, 'panel':r['panel']})
    # 不属于原C/G的文件即使存在，也不能被遍历/作为新增实例导入。
    (base/'cases/repair_only.json').write_text('not JSON: must never be read')
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'RESULTS', tmp_path/'new_results')
    monkeypatch.setattr(runtime, 'raw_identity', lambda *args:({}, None, rows, {'fingerprint':'synthetic'}))
    def forbidden(*_, **__): raise AssertionError('原网络导入不能启动GPU')
    monkeypatch.setattr(config, 'require_device', forbidden)
    monkeypatch.setattr(config, 'budget', forbidden)
    result = runtime.run_source('t5_base','original','dev')
    assert result['count']==200 and result['gpu_calls']==0
    restored, _ = runtime.raw_records('t5_base','original','dev')
    assert len(restored)==200 and {r['sample_id'] for r in restored}=={r['sample_id'] for r in records}
    assert all(sha256(p)==value for p,value in hashes.items())
    assert runtime.run_source('t5_base','original','dev')==result


def test_calibration_frozen_binding_rejects_changed_development_source(tmp_path, monkeypatch):
    rows = synthetic()
    identity = {'fingerprint':'synthetic_dev', 'source':{'V':'synthetic'}}
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    monkeypatch.setattr(config, 'sources', lambda:{})
    monkeypatch.setattr(runtime, 'raw_records', lambda *args:(rows, identity))
    first = runtime.fit('t5_base','balanced')
    assert first==runtime.fit('t5_base','balanced')
    assert first==runtime.load_calibration('t5_base','balanced',identity)
    rows[0]['target_text']='invalid | step=1 | reason=obstacle_collision'
    with pytest.raises(ValueError): runtime.fit('t5_base','balanced')
    with pytest.raises(ValueError): runtime.load_calibration('t5_base','balanced',identity)


def test_cpu_evaluation_replay_never_calls_repair_or_model(tmp_path, monkeypatch):
    records = synthetic()
    grid = Grid(6, 6, frozenset({(0,1)}), (0,0), (0,2))
    for r in records:
        r['row'] = {**grid_to_dict(grid), 'sample_id':r['sample_id'], 'environment_id':r['environment_id'],
                    'candidate_plan':['right'], 'shortest_distance':2, 'trace_labels':r['labels'],
                    'target_text':r['target_text'], 'unchecked_endpoint_is_goal':False}
        tags, text = calibration.decode(r['probabilities'], [0.]*4)
        r['raw_prediction'] = {'text':text, 'failure':None, 'generated_tokens':0}
        r['raw_detail'] = {'tags':tags, 'coordinate_predictions':[[0,1],[0,1]],
            'continuous_coordinate_predictions':[[0.,1.],[0.,1.]], 'executor_used':False,
            'computed_state_in_input':False}
        r['source_case_sha256'] = digest(r['sample_id'])
    monkeypatch.setattr(config, 'RESULTS', tmp_path)
    monkeypatch.setattr(config, 'sources', lambda:{})
    monkeypatch.setattr(config, 'sha256', lambda _: 'fake')
    monkeypatch.setattr(runtime, 'raw_records', lambda *args:(records, {'fingerprint':'raw', 'source':{}}))
    fitted = {'fingerprint':'fitted', 'calibration':{'local':{'biases':[0.]*4},
              'development_oof':{'diagnostic_only':True}}}
    monkeypatch.setattr(runtime, 'load_calibration', lambda *args:fitted)
    def forbidden(*_, **__): raise AssertionError('CPU重放不能运行网络或修复')
    monkeypatch.setattr(runtime, 'run_source', forbidden)
    monkeypatch.setattr(config, 'require_device', forbidden)
    report = runtime.evaluate('t5_base', 'balanced_local', 'dev')
    assert report['count']==200 and report['panels']['C140']['count']==140
    assert report['panels']['C140']['valid_count']==60 and report['panels']['C_invalid80']['count']==80
    assert report['panels']['G60']['count']==60
    assert report['scope']['repair_candidates_used'] is False
    assert report['scope']['coordinate_supervision_retained']
    assert report==runtime.evaluate('t5_base','balanced_local','dev')
    review = reporting.review(['t5_base'], ['balanced_local'], 'dev')
    assert review['verification_predictions_replayed']==200
    summary = reporting.summarize(['t5_base'], ['balanced_local'], 'dev')
    assert summary['complete']
    stored = read_json(tmp_path/'t5_base/dev/balanced_local/cases/sample0.json')
    assert stored['detail']['probabilities']!=stored['detail']['raw_probabilities']



def test_registered_completed_training_reuse_is_exact_and_rejects_training_changes():
    dependencies={p:'unchanged' for p in config.TRAINING_DEPENDENCIES}
    payload={'config':{'epochs':3},'dataset':'same','sources':{**dependencies,'eval.py':'before'}}
    trained={'fingerprint':digest(payload),**payload}
    payload={**payload,'sources':{**dependencies,'eval.py':'after'}}
    current={'fingerprint':digest(payload),**payload}
    text=(config.ROOT/'src/gridpath/verify_multitask_pathwise_v3/training.py').read_text()
    entry={'original_training_binding':trained,'accepted_current_sources':current['sources'],
           'unchanged_training_dependencies':dependencies,
           'unchanged_training_loop_digest':digest(text[text.index('    target_device = require_device'):])}
    config.validate_training_reuse(trained,current,entry)
    changed=deepcopy(current);changed['config']['epochs']=4
    changed['fingerprint']=digest({k:v for k,v in changed.items() if k!='fingerprint'})
    with pytest.raises(ValueError):config.validate_training_reuse(trained,changed,entry)
    changed=deepcopy(current);changed['sources'][config.TRAINING_DEPENDENCIES[0]]='wrong'
    changed['fingerprint']=digest({k:v for k,v in changed.items() if k!='fingerprint'})
    with pytest.raises(ValueError):config.validate_training_reuse(trained,changed,entry)
    missing=deepcopy(entry);missing['unchanged_training_dependencies']={}
    with pytest.raises(ValueError):config.validate_training_reuse(trained,current,missing)
