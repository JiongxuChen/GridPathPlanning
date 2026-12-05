from baseline.common.provenance import dataset_identity
"""两份pathwise网络分数、四种解码；不调用生成模型或修复模型。"""
from copy import deepcopy
from dataclasses import asdict
import time

from baseline.common.training_config import read_json, sha256, digest
from baseline.planning.protocol import aggregate, TAGS
from baseline.common.data_schema import grid_from_record
from improve_verify.pathwise_tracker import runtime as frozen_runtime, calibration
from improve_verify.pathwise_study import METHOD, VARIANTS
from improve_verify.pathwise_study import config


def raw_directory(model, split):
    return config.RESULTS/'raw/no_tracker'/model/split


def raw_identity(model, split):
    cfg, path, source = config.source_model(model, 'no_tracker')
    rows, gh = config.verification_rows(model, split)
    value = {'method': METHOD, 'network': 'no_tracker', 'model': model, 'split': split,
        'source': source, 'dataset': dataset_identity(config.MANIFEST), 'sources': config.sources(),
        'input_records': digest(rows), 'G_files': gh,
        'protocol': 'verification_only_original_C140_G60_no_repair_candidates'}
    from baseline.common.provenance import artifact
    return cfg,path,rows,artifact(f'raw:no_tracker:{model}:{split}',{'fingerprint':digest(value),**value})


def raw_records(model, network, split):
    if network == 'tracker':
        # 唯一导入来源是本方法已完成的tracker权重/分数，与另一multitask实验无关。
        return frozen_runtime.raw_records(model, 'balanced', split)
    if network != 'no_tracker':
        raise ValueError('未知网络')
    _, _, rows, identity = raw_identity(model, split)
    directory = raw_directory(model, split)
    if read_json(directory/'binding.json') != identity:
        raise ValueError('原始分数来源变更')
    summary = read_json(directory/'summary.json')
    if summary['fingerprint'] != identity['fingerprint'] or summary['count'] != 200:
        raise ValueError('原始分数未完整结束')
    records = []
    for item in rows:
        row = item['row']; path = directory/'cases'/f'{row["sample_id"]}.json'
        saved = read_json(path); detail = saved['detail']
        if (saved['fingerprint'] != identity['fingerprint'] or saved['row_digest'] != digest(row)
                or saved['sample_id'] != row['sample_id'] or saved['panel'] != item['panel']
                or saved['prediction']['failure'] is not None
                or len(detail['probabilities']) != len(row['candidate_plan'])+1
                or aggregate(detail['tags'], len(row['candidate_plan'])) != saved['prediction']['text']
                or detail.get('executor_used') is not False or detail.get('tracker') is not False
                or detail.get('computed_state_in_input') is not False):
            raise ValueError('no_tracker逐例绑定/预测协议不符')
        # 同时检查概率有限性、数量与归一化。
        if calibration.decode(detail['probabilities'], [0.]*4)[0] != detail['tags']:
            raise ValueError('保存的原始分数与贪心标签不符')
        records.append({'sample_id': row['sample_id'], 'environment_id': row['environment_id'],
            'split': split, 'panel': item['panel'], 'labels': row['trace_labels'], 'target_text': row['target_text'],
            'probabilities': detail['probabilities'], 'row': row, 'raw_prediction': saved['prediction'],
            'raw_detail': detail, 'source_case_sha256': sha256(path)})
    return records, identity


def run_source(model, network, split, device='cuda:0', min_free_gib=4.):
    if network == 'tracker':
        return frozen_runtime.run_source(model, 'balanced', split, device, min_free_gib)
    cfg, path, rows, identity = raw_identity(model, split)
    directory = raw_directory(model, split)
    config.write_frozen(directory/'binding.json', identity)
    if (directory/'summary.json').exists():
        raw_records(model, network, split)
        return read_json(directory/'summary.json')
    import torch
    from transformers import AutoTokenizer
    from baseline.common.training_helpers import seed_everything
    from improve_verify.pathwise_study.network import MultitaskVerifier, Verifier
    target = config.require_device(device, min_free_gib)
    with config.budget(model, 'no_tracker_source_'+split) as resource:
        seed_everything(42); torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        network_model = MultitaskVerifier.from_pretrained(path, local_files_only=True).to(target).eval()
        verifier = Verifier(network_model, tok, cfg, resource)
        for item in rows:
            row = item['row']; case_path = directory/'cases'/f'{row["sample_id"]}.json'
            if case_path.exists():
                saved = read_json(case_path)
                if (saved['fingerprint'] != identity['fingerprint'] or saved['row_digest'] != digest(row)
                        or saved['panel'] != item['panel'] or saved['prediction']['failure'] is not None):
                    raise ValueError('中断现场身份不符，拒绝覆盖')
                continue
            prediction, detail = verifier(grid_from_record(row), row['candidate_plan'])
            config.write_frozen(case_path, {'fingerprint': identity['fingerprint'], 'row_digest': digest(row),
                'sample_id': row['sample_id'], 'panel': item['panel'],
                'prediction': asdict(prediction), 'detail': detail, 'provenance': 'fresh_neural_forward'})
        result = {'fingerprint': identity['fingerprint'], 'network': network, 'count': 200,
            'seconds_this_session': time.perf_counter()-start, 'actual_verify_calls_this_session': verifier.calls,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'generate_calls': 0, 'repair_calls': 0,
            'GPU_cost_source': 'shared_project_ledger_includes_resumed_sessions'}
        config.write_frozen(directory/'summary.json', result)
    raw_records(model, network, split)
    return result


def calibration_path(model, network):
    return config.ROOT/f'configs/{METHOD}/study/{model}/{network}/calibration.json'


def fit(model, network):
    records, identity = raw_records(model, network, 'dev')
    path = calibration_path(model, network)
    common = {'method': METHOD, 'network': network, 'model': model, 'source': identity,
        'sources': config.sources(), 'recipe': config.recipe(), 'dev_records_digest': digest(records)}
    if path.exists():
        value = read_json(path)
        if (any(value[k] != v for k, v in common.items())
                or value['fingerprint'] != digest({k: v for k, v in value.items() if k != 'fingerprint'})):
            raise ValueError('开发校准身份变化，拒绝覆盖或重新选择')
        return value
    if network == 'tracker':
        # 已有四偏置及留出诊断保持不变；缺失时只拟合本方法的开发分数。
        result = frozen_runtime.fit(model, 'balanced')['calibration']
    else:
        result = calibration.fit(records, 5)
    value = {**common, 'calibration': result}
    value = {'fingerprint': digest(value), **value}
    config.write_frozen(path, value)
    return value


def load_calibration(model, network, source):
    value = read_json(calibration_path(model, network))
    records, dev_source = raw_records(model, network, 'dev')
    if (value['fingerprint'] != digest({k: v for k, v in value.items() if k != 'fingerprint'})
            or value['source'] != dev_source or value['dev_records_digest'] != digest(records)
            or value['sources'] != config.sources() or value['recipe'] != config.recipe()
            or value['network'] != network or value['model'] != model
            or dev_source['source'] != source['source']):
        raise ValueError('校准的源码、开发分数或测试网络来源变更')
    return value


def prediction_for(record, biases):
    tags, text = calibration.decode(record['probabilities'], biases)
    # 关闭校准精确保留原softmax；避免把重新归一化差异混作校准效果。
    probabilities = (calibration.calibrated_probabilities(record['probabilities'], biases)
                     if any(biases) else deepcopy(record['probabilities']))
    return {'sample_id': record['sample_id'],
        'prediction': {'text': text, 'failure': None, 'generated_tokens': 0},
        'detail': {**deepcopy(record['raw_detail']), 'tags': tags, 'tag_names': [TAGS[t] for t in tags],
            'probabilities': probabilities, 'raw_probabilities': record['probabilities'],
            'calibration_biases': biases, 'executor_used': False, 'new_prompt_facts': False}}


def evaluate(model, variant, split):
    from improve_verify.pathwise_study.reporting import report_for
    setting = VARIANTS[variant]
    records, identity = raw_records(model, setting.network, split)
    fitted = load_calibration(model, setting.network, identity) if setting.calibrated else None
    biases = fitted['calibration']['local']['biases'] if fitted else [0.]*4
    payload = {'method': METHOD, 'model': model, 'variant': variant, 'split': split,
        'tracker': setting.tracker, 'calibrated': setting.calibrated,
        'raw_identity': identity['fingerprint'],
        'raw_cases': {r['sample_id']: r['source_case_sha256'] for r in records},
        'calibration': fitted['fingerprint'] if fitted else None, 'biases': biases,
        'sources': config.sources(), 'dataset': dataset_identity(config.MANIFEST)}
    from baseline.common.provenance import artifact
    binding=artifact(f'eval:pathwise:{model}:{split}:{variant}',{'fingerprint':digest(payload),**payload})
    directory = config.RESULTS/model/split/variant
    config.write_frozen(directory/'binding.json', binding)
    predictions = []
    for row in records:
        prediction = prediction_for(row, biases)
        if not setting.calibrated and (prediction['detail']['tags'] != row['raw_detail']['tags']
                or prediction['prediction']['text'] != row['raw_prediction']['text']):
            raise ValueError('零偏置必须逐例复现原始神经解码')
        config.write_frozen(directory/'cases'/f'{row["sample_id"]}.json',
            {'fingerprint': binding['fingerprint'], 'panel': row['panel'],
             'row_digest': digest(row['row']), **prediction})
        predictions.append(prediction)
    result = report_for(records, predictions, binding, fitted)
    config.write_frozen(directory/'summary.json', result)
    return result
