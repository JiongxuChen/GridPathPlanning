"""仅为新消融建立校准身份；旧网络、源码与模型锁均只读复用。"""
from pathlib import Path
import yaml
from ..baseline_v3.data import ROOT, MANIFEST, load
from ..training_config import read_json, write_json, sha256, digest
from ..experiments.data import canonical_row
from ..planning.protocol import actions_of, aggregate
from ..verify_multitask_calibrated.calibration import fit
from . import METHOD, DEFAULT_VARIANTS, variant_for, is_new

RECIPE = ROOT / 'configs/improvement_verify_multitask.yaml'
STUDY = ROOT / 'results/improvements' / METHOD
LEDGER = ROOT / 'manifests/gpu_budget_total.json'


def recipe():
    result = yaml.safe_load(RECIPE.read_text())
    expected = {'version': 'gridpath.multitask_study.1', 'method': METHOD, 'baseline': 'v3',
        'primary_model': 't5_base', 'default_variants': list(DEFAULT_VARIANTS),
        'optional_variants': ['no_coordinate'], 'training_records': 4000,
        'generate_records': 3000, 'verify_records': 1000, 'max_epochs': 3,
        'calibration_split': 'dev', 'calibration_records': 200,
        'calibration_objective': 'per_record_then_global_class_balanced_error',
        'checkpoint_policy': 'fixed_third_epoch_latest',
        'evaluation_protocol': 'G60_C140_shared_invalid80_four_routes_one_attempt',
        'new_prompt_facts': False}
    if result != expected:
        raise ValueError('统一研究方案固定，不能按测试调配方')
    return result


def source_module(variant):
    v = variant_for(variant)
    if v.tracker:
        from ..verify_multitask_tracker import config
    else:
        from ..verify_v3 import config
    return config


def config_for(variant, model):
    v = variant_for(variant)
    return {**source_module(v.key).config_for(v.source, model), **recipe(),
        'method': v.backend, 'study_method': METHOD, 'study_variant': v.key,
        'tracker': v.tracker, 'coordinate_weight': v.coordinate_weight,
        'calibration_directory': f'configs/{v.backend}/{model}'}


def source_files():
    return sorted([*Path(__file__).parent.glob('*.py'), RECIPE,
        ROOT / 'scripts/internal/multitask_improvement.py', ROOT / 'scripts/internal/run_multitask_improvement.sh'])


def development_source(variant, model):
    v = variant_for(variant)
    _, vpath, binding = source_module(v.key).completed_model(v.source, model)
    directory = ROOT / f'results/{v.source}/{model}/dev'
    evaluation = read_json(directory / 'binding.json')
    report = read_json(directory / 'summary.json')
    files = {k: x for k, x in read_json(vpath / 'checkpoint.json')['files'].items() if k != 'training_state.pt'}
    if ((report['method'], report['model'], report['split']) != (v.source, model, 'dev')
        or report['fingerprint'] != evaluation['fingerprint'] or evaluation['V'] != binding['fingerprint']
        or evaluation['V_files'] != files or evaluation['dataset'] != sha256(MANIFEST)):
        raise ValueError('需要身份一致的源网络开发评价')
    if read_json(ROOT / f'results/{v.source}/review_dev.json')['status'] != 'passed':
        raise ValueError('先完成源开发CPU复核')
    records, hashes = [], {}
    data = load(['dev_verify', 'dev_generate'])
    for role in ('verify', 'generate'):
        for row in data['dev_' + role]:
            p = directory / ('verification_cases' if role == 'verify' else 'cases') / f'{row["sample_id"]}.json'
            case = read_json(p)
            if case['row_digest'] != digest(row):
                raise ValueError('源开发样本改变')
            actual = row if role == 'verify' else canonical_row({**row, 'task': 'VERIFY',
                'candidate_plan': actions_of(case['initial']['text'])})
            prediction = case['self_verification']
            detail = prediction['detail']
            if prediction['prediction']['failure'] is not None:
                raise ValueError('校准不能忽略源接口失败')
            if aggregate(detail['tags'], len(actual['candidate_plan'])) != prediction['effective_label']:
                raise ValueError('源标签与逐步分数不一致')
            records.append({'sample_id': row['sample_id'], 'split': 'dev',
                'panel': 'C140' if role == 'verify' else 'G60', 'labels': actual['trace_labels'],
                'probabilities': detail['probabilities']})
            hashes[str(p.relative_to(ROOT))] = sha256(p)
    if len(records) != 200 or len({r['sample_id'] for r in records}) != 200:
        raise ValueError('严格复用开发G60+C140共200条')
    identity = {'source_method': v.source, 'model': model, 'V': binding['fingerprint'],
        'V_files': files, 'dataset': sha256(MANIFEST), 'source_dev_fingerprint': evaluation['fingerprint'],
        'source_code': binding['sources'], 'dev_files': hashes}
    return records, identity


def fit_calibration(variant, model):
    v = variant_for(variant)
    if not is_new(v.key):
        raise ValueError('本函数只创建新消融身份')
    records, identity = development_source(v.key, model)
    value = {'method': v.backend, 'study_method': METHOD, 'variant': v.key, 'model': model,
        'policy': recipe(), 'source': identity, 'calibration': fit(records),
        'development_records_digest': digest(records),
        'sources': {str(p.relative_to(ROOT)): sha256(p) for p in source_files()}}
    value = {'fingerprint': digest(value), **value}
    path = ROOT / config_for(v.key, model)['calibration_directory'] / 'calibration.json'
    if path.exists() and read_json(path) != value:
        raise ValueError('校准已冻结，拒绝覆盖不同身份或参数')
    write_json(path, value)
    return {'variant': v.key, 'model': model, 'fingerprint': value['fingerprint'],
        'biases': value['calibration']['biases'], 'new_training_updates': 0}


def completed_model(variant, model):
    v = variant_for(variant)
    cfg = config_for(v.key, model)
    value = read_json(ROOT / cfg['calibration_directory'] / 'calibration.json')
    _, vpath, original = source_module(v.key).completed_model(v.source, model)
    body = {k: x for k, x in value.items() if k != 'fingerprint'}
    actual_files = {k: x for k, x in read_json(vpath / 'checkpoint.json')['files'].items() if k != 'training_state.pt'}
    if (value['fingerprint'] != digest(body) or value['variant'] != v.key or value['method'] != v.backend
        or value['model'] != model or value['policy'] != recipe()
        or value['source']['V'] != original['fingerprint'] or value['source']['V_files'] != actual_files
        or value['source']['source_code'] != original['sources']
        or value['source']['dataset'] != sha256(MANIFEST)
        or value['sources'] != {str(p.relative_to(ROOT)): sha256(p) for p in source_files()}):
        raise ValueError('校准来源、源码、数据或实际权重发生改变')
    if value['calibration']['fit_split'] != 'dev' or value['calibration']['records'] != 200:
        raise ValueError('只能使用开发200条的全局偏置')
    for key, expected in value['source']['dev_files'].items():
        if sha256(ROOT / key) != expected:
            raise ValueError('校准开发来源改变')
    return {**cfg, 'calibration_biases': value['calibration']['biases']}, vpath, value


def evaluation_binding(method, model, split):
    v = variant_for(method)
    source_cfg, _, original, gpath, _ = source_module(v.key).evaluation_binding(v.source, model, split)
    cfg, vpath, value = completed_model(v.key, model)
    payload = {**original, 'method': v.backend, 'study_method': METHOD, 'study_variant': v.key,
        'V': value['fingerprint'], 'source_V': original['V'], 'calibration_fingerprint': value['fingerprint'],
        'calibration_biases': cfg['calibration_biases'],
        'source_binding': original['fingerprint'], 'calibration_sources': value['sources']}
    payload.pop('fingerprint')
    # 路径生成使用G配置；不能让V的64-token上限覆盖G/修复的256-token预算。
    path_cfg = {**source_cfg, 'method': v.backend, 'study_method': METHOD, 'study_variant': v.key,
        'tracker': v.tracker, 'calibration_biases': cfg['calibration_biases'],
        'auxiliary_weight': cfg['auxiliary_weight'],
        'spatial_auxiliary_weight': cfg.get('spatial_auxiliary_weight', 0.)}
    return path_cfg, cfg, {'fingerprint': digest(payload), **payload}, gpath, vpath


def budget(method, model, stage):
    from ..resources import GPUBudget
    cfg = config_for(method, model)
    return GPUBudget(LEDGER, cfg['gpu_hours_cap'], cfg['session_wall_seconds'], f'{cfg["method"]}:{model}:{stage}')
