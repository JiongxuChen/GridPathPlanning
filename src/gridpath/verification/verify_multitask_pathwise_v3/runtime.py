"""只评价原C140及原G60；无修复候选、无生成模型前向、无修复调用。"""
from dataclasses import asdict
from copy import deepcopy
import time

from ..training_config import read_json, write_json, sha256, digest
from ..planning.protocol import actions_of, aggregate, TAGS
from ..data_schema import grid_from_record
from ..verify_multitask_tracker.verification import Verifier
from ..verify_multitask_tracker.model import TrackerVerifier
from ..verify_multitask_tracker import METHOD as ORIGINAL
from . import METHOD, VARIANTS
from . import config, calibration


def raw_directory(model, network, split):
    return config.RESULTS/'raw'/network/model/split


def raw_identity(model, network, split):
    cfg, path, identity = config.source_model(model, network)
    rows, gh = config.verification_rows(model, split)
    value = {'method': METHOD, 'network': network, 'model': model, 'split': split,
             'source': identity, 'dataset': sha256(config.MANIFEST), 'sources': config.sources(),
             'input_records': digest(rows), 'G_files': gh,
             'protocol': 'verification_only_original_C140_G60_no_repair_candidates'}
    if network == 'original':
        base = config.ROOT/f'results/{ORIGINAL}/{model}/{split}'
        saved = read_json(base/'binding.json'); summary = read_json(base/'summary.json')
        if (saved['V'] != identity['V'] or saved['V_files'] != identity['V_files']
                or saved['dataset'] != value['dataset'] or saved['fingerprint'] != summary['fingerprint']):
            raise ValueError('原网络预测绑定不符')
        source_paths = []
        for item in rows:
            row = item['row']
            source_paths.append(base/('verification_cases' if item['panel']=='C140' else 'cases')/f'{row["sample_id"]}.json')
        value['import_sources'] = {str(p.relative_to(config.ROOT)): sha256(p)
                                   for p in [base/'binding.json', base/'summary.json', *source_paths]}
    return cfg, path, rows, {'fingerprint': digest(value), **value}


def raw_records(model, network, split):
    """重放入口严格核对输入、权重和每个逐例身份。"""
    _, _, rows, identity = raw_identity(model, network, split)
    directory = raw_directory(model, network, split)
    if read_json(directory/'binding.json') != identity:
        raise ValueError('原始预测身份变更')
    saved_summary = read_json(directory/'summary.json')
    if saved_summary['fingerprint'] != identity['fingerprint'] or saved_summary['count'] != 200:
        raise ValueError('原始预测尚未完整结束')
    records = []
    for item in rows:
        row = item['row']
        p = directory/'cases'/f'{row["sample_id"]}.json'
        saved = read_json(p)
        if (saved['fingerprint'] != identity['fingerprint'] or saved['row_digest'] != digest(row)
                or saved['panel'] != item['panel'] or saved['prediction']['failure'] is not None):
            raise ValueError('原始验证逐例身份/接口不符')
        detail = saved['detail']
        if (len(detail['probabilities']) != len(row['candidate_plan'])+1
                or aggregate(detail['tags'], len(row['candidate_plan'])) != saved['prediction']['text']
                or detail.get('executor_used') is not False or detail.get('computed_state_in_input') is not False):
            raise ValueError('验证来源/协议不符')
        records.append({'sample_id': row['sample_id'], 'environment_id': row['environment_id'],
            'split': split, 'panel': item['panel'], 'labels': row['trace_labels'],
            'target_text': row['target_text'], 'probabilities': detail['probabilities'],
            'row': row, 'raw_prediction': saved['prediction'], 'raw_detail': detail,
            'source_case_sha256': sha256(p)})
    return records, identity


def run_source(model, network, split, device='cuda:0', min_free_gib=4.):
    cfg, path, rows, identity = raw_identity(model, network, split)
    directory = raw_directory(model, network, split)
    config.write_frozen(directory/'binding.json', identity)
    if (directory/'summary.json').exists():
        raw_records(model, network, split)
        return read_json(directory/'summary.json')
    if network == 'original':
        base = config.ROOT/f'results/{ORIGINAL}/{model}/{split}'
        for item in rows:
            row = item['row']
            old = read_json(base/('verification_cases' if item['panel']=='C140' else 'cases')/f'{row["sample_id"]}.json')
            if (item['panel']=='C140' and old['row_digest'] != digest(row)):
                raise ValueError('原C140输入不符')
            if item['panel']=='G60' and actions_of(old['initial']['text']) != row['candidate_plan']:
                raise ValueError('原G60路径不符')
            p = old['self_verification']['prediction']; detail = old['self_verification']['detail']
            if p['failure'] is not None:
                raise ValueError('原始验证预测存在接口失败')
            saved = {'fingerprint': identity['fingerprint'], 'row_digest': digest(row),
                     'sample_id': row['sample_id'], 'panel': item['panel'],
                     'prediction': p, 'detail': detail, 'provenance': 'read_only_original_network_output'}
            config.write_frozen(directory/'cases'/f'{row["sample_id"]}.json', saved)
        result = {'fingerprint': identity['fingerprint'], 'count': 200, 'network': network,
                  'gpu_calls': 0, 'original_outputs_imported': 200}
        config.write_frozen(directory/'summary.json', result)
        return result
    import torch
    from transformers import AutoTokenizer
    from ..training_helpers import seed_everything
    target = config.require_device(device, min_free_gib)
    with config.budget(model, 'source_'+split) as resource:
        seed_everything(42); torch.cuda.reset_peak_memory_stats(); began = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        network_model = TrackerVerifier.from_pretrained(path, local_files_only=True).to(target).eval()
        verifier = Verifier(network_model, tok, cfg, resource, directory/'cache')
        for item in rows:
            row = item['row']; case_path = directory/'cases'/f'{row["sample_id"]}.json'
            if case_path.exists():
                c = read_json(case_path)
                if c['fingerprint'] != identity['fingerprint'] or c['row_digest'] != digest(row):
                    raise ValueError('未完成逐例身份不符')
                continue
            prediction, detail = verifier(grid_from_record(row), row['candidate_plan'])
            if prediction.failure is not None:
                raise ValueError('验证接口失败，保留现场：'+str(detail))
            config.write_frozen(case_path, {'fingerprint': identity['fingerprint'],
                'row_digest': digest(row), 'sample_id': row['sample_id'], 'panel': item['panel'],
                'prediction': asdict(prediction), 'detail': detail, 'provenance': 'fresh_neural_forward'})
        result = {'fingerprint': identity['fingerprint'], 'count': 200, 'network': network,
            'seconds_this_session': time.perf_counter()-began, 'actual_verify_calls_this_session': verifier.calls,
            'cache_hits_this_session': verifier.hits, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'generate_calls': 0, 'repair_calls': 0, 'GPU_cost_source': 'shared_project_ledger_includes_resumed_sessions'}
        config.write_frozen(directory/'summary.json', result)
    return result


def calibration_path(model, network):
    return config.ROOT/f'configs/{METHOD}/{model}/{network}/calibration.json'


def fit(model, network):
    records, identity = raw_records(model, network, 'dev')
    path = calibration_path(model, network)
    common = {'method': METHOD, 'network': network, 'model': model,
              'source': identity, 'sources': config.sources(), 'recipe': config.recipe(),
              'dev_records_digest': digest(records)}
    if path.exists():
        value = read_json(path)
        if {k: value[k] for k in common} != common or value['fingerprint'] != digest({k:v for k,v in value.items() if k!='fingerprint'}):
            raise ValueError('校准来源变更，禁止重拟合/覆盖')
        return value
    result = calibration.fit(records, config.recipe()['development_diagnostic_folds'])
    if network == 'original':
        from ..verify_multitask_calibrated import METHOD as OLD_CALIBRATED
        old = read_json(config.ROOT/f'configs/{OLD_CALIBRATED}/{model}/calibration.json')
        if result['local']['biases'] != old['calibration']['biases']:
            raise ValueError('原损失＋原校准必须精确重现冻结四偏置')
        common['original_calibration_sha256'] = sha256(config.ROOT/f'configs/{OLD_CALIBRATED}/{model}/calibration.json')
    value = {**common, 'calibration': result}
    value = {'fingerprint': digest(value), **value}
    config.write_frozen(path, value)
    return value


def load_calibration(model, network, raw_identity_value=None):
    value = read_json(calibration_path(model, network))
    if (value['fingerprint'] != digest({k:v for k,v in value.items() if k!='fingerprint'})
            or value['sources'] != config.sources() or value['recipe'] != config.recipe()
            or value['model'] != model or value['network'] != network):
        raise ValueError('校准身份变更')
    # 始终重新校验开发来源，不用测试记录拟合/选择。
    records, identity = raw_records(model, network, 'dev')
    if value['source'] != identity or value['dev_records_digest'] != digest(records):
        raise ValueError('校准的开发来源变更')
    if raw_identity_value is not None and value['source']['source'] != raw_identity_value['source']:
        raise ValueError('测试网络与校准网络不一致')
    if network == 'original':
        path = config.ROOT/f'configs/improvement_verify_multitask_calibrated_v3/{model}/calibration.json'
        if value.get('original_calibration_sha256') != sha256(path):
            raise ValueError('原主线的冻结校准已改变')
    return value


def freeze_development(models, variants):
    """完整性锁，不设性能门槛、不按测试选配置。"""
    entries = {}
    for model in models:
        entries[model] = {}
        for variant in variants:
            path = config.RESULTS/model/'dev'/variant/'summary.json'
            report = read_json(path)
            if report['count'] != 200:
                raise ValueError('开发评价未完整结束')
            entries[model][variant] = report['fingerprint']
    value = {'method': METHOD, 'models': sorted(models), 'variants': sorted(variants), 'entries': entries,
             'sources': config.sources(), 'dataset': sha256(config.MANIFEST),
             'selection': 'T5-base fixed Part2; all selected ablations reported; no performance gate',
             'tests_previously_inspected': True, 'fresh_blind_test': False}
    config.write_frozen(config.RESULTS/'development_lock.json', value)
    return value


def begin_tests(models, variants):
    lock = read_json(config.RESULTS/'development_lock.json')
    if (lock['models'] != sorted(models) or lock['variants'] != sorted(variants)
            or lock['sources'] != config.sources() or lock['dataset'] != sha256(config.MANIFEST)):
        raise ValueError('先完成相同模型／配置集合的开发评价')
    freeze_development(models, variants)
    config.write_frozen(config.RESULTS/'test_usage.json', {'method': METHOD,
        'development_lock': sha256(config.RESULTS/'development_lock.json'),
        'dataset': sha256(config.MANIFEST), 'fixed_panel_research': True, 'fresh_blind_test': False})


def evaluate(model, variant, split):
    from .reporting import report_for
    network, _ = VARIANTS[variant]
    records, identity = raw_records(model, network, split)
    fitted = load_calibration(model, network, identity)
    biases = fitted['calibration']['local']['biases']
    payload = {'method': METHOD, 'model': model, 'variant': variant, 'split': split,
        'raw_identity': identity['fingerprint'], 'raw_cases': {r['sample_id']:r['source_case_sha256'] for r in records},
        'calibration': fitted['fingerprint'], 'biases': biases,
        'sources': config.sources(), 'dataset': sha256(config.MANIFEST)}
    binding = {'fingerprint': digest(payload), **payload}
    directory = config.RESULTS/model/split/variant
    config.write_frozen(directory/'binding.json', binding)
    predictions = []
    for row in records:
        tags, text = calibration.decode(row['probabilities'], biases)
        if variant == 'original_local':
            old_method = 'improvement_verify_multitask_calibrated_v3'
            path = config.ROOT/f'results/{old_method}/{model}/{split}'/(
                'verification_cases' if row['panel']=='C140' else 'cases')/f'{row["sample_id"]}.json'
            old = read_json(path)['self_verification']
            if old['prediction']['text'] != text or old['detail']['tags'] != tags:
                raise ValueError('原损失＋原校准未逐例复现当前multitask')
        prediction = {'sample_id': row['sample_id'], 'prediction': {'text': text, 'failure': None, 'generated_tokens': 0},
            'detail': {**deepcopy(row['raw_detail']), 'tags': tags, 'tag_names': [TAGS[t] for t in tags],
                'probabilities': calibration.calibrated_probabilities(row['probabilities'], biases),
                'raw_probabilities': row['probabilities'], 'calibration_biases': biases,
                'executor_used': False, 'new_prompt_facts': False}}
        saved = {'fingerprint': binding['fingerprint'], 'sample_id': row['sample_id'], 'panel': row['panel'],
                 'row_digest': digest(row['row']), **prediction}
        config.write_frozen(directory/'cases'/f'{row["sample_id"]}.json', saved)
        predictions.append(prediction)
    result = report_for(records, predictions, binding, fitted)
    config.write_frozen(directory/'summary.json', result)
    return result

