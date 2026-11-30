"""多任务＋tracker＋calibrated统一流程；正式任务仅由显式命令启动。"""
import argparse
import json
from ..training_config import model_keys, read_json, write_json
from ..baseline_v3 import evaluation
from ..baseline_v3.data import audit
from . import VARIANTS, DEFAULT_VARIANTS, METHOD, variant_for, is_new
from . import config, runtime, reporting


def source_runtime(variant):
    if variant_for(variant).tracker:
        from ..verify_multitask_tracker import runtime as module
    else:
        from ..verify_v3 import runtime as module
    return module


def backend_runtime(variant):
    v = variant_for(variant)
    if is_new(v.key):
        return runtime
    if v.key in ('main', 'no_calibration'):
        from ..verify_multitask_calibrated import runtime as module
    else:
        from ..verify_v3 import runtime as module
    return module


def evaluate(variant, models, split, source=False, run=True):
    v = variant_for(variant)
    module = source_runtime(v.key) if source else backend_runtime(v.key)
    method = v.source if source else v.backend
    marker = config.ROOT / f'manifests/test_usage_{method}.json'
    if split == 'dev' and marker.exists():
        lock = read_json(config.ROOT / f'configs/{method}/primary_model.json')
        if set(models) != {c['model'] for c in lock['candidates']}:
            raise ValueError('测试后不得改变开发模型集合；使用同一集合或独立复现目录')
    if run:
        for model in models:
            print(f'{v.key}: {method}/{model}/{split}', flush=True)
            module.run(method, model, split)
    with module.active(method):
        evaluation.summarize_files(method, split, models)
        if split == 'dev':
            module.freeze_development(method, models=models)
        return evaluation.review(method, split, models)


def prepare(variants, models):
    from ..verify_multitask_tracker.preparation import source_integrity
    checked = audit()
    entries = read_json(config.LEDGER)['entries']
    hours = sum(e['wall_seconds'] for e in entries) / 3600
    if any(e['status'] == 'running' for e in entries) or hours >= 20:
        raise ValueError('GPU会话或预算需核对；不清除历史账本')
    result = {'method': METHOD, 'status': 'passed', 'gpu_calls': 0, 'new_calibration_fit': False,
        'data': checked, 'source_integrity': source_integrity(), 'gpu_hours_used': hours,
        'models': {}, 'policy': config.recipe()}
    for model in models:
        result['models'][model] = {}
        for key in variants:
            v = variant_for(key)
            try:
                _, path, binding = config.source_module(key).completed_model(v.source, model)
                source = {'status': 'complete', 'checkpoint': str(path.relative_to(config.ROOT)),
                    'training_fingerprint': binding['fingerprint'], 'max_updates': 750,
                    'max_record_exposures': 3000}
            except FileNotFoundError:
                source = {'status': 'needs_training', 'max_updates': 750, 'max_record_exposures': 3000}
            dev_ready = (config.ROOT / f'results/{v.source}/{model}/dev/summary.json').exists()
            if source['status'] == 'complete' and dev_ready:
                rows, _ = config.development_source(key, model)
                source['source_dev_records'] = len(rows)
            source['calibration'] = 'not_applicable' if not v.calibrated else 'pending'
            if is_new(key):
                if (config.ROOT / config.config_for(key, model)['calibration_directory'] / 'calibration.json').exists():
                    config.completed_model(key, model)
                    source['calibration'] = 'complete'
            elif key == 'main':
                from ..verify_multitask_calibrated import config as original
                if original.calibration_path(v.backend, model).exists():
                    original.completed_model(v.backend, model)
                    source['calibration'] = 'complete'
            result['models'][model][key] = source
    reporting.index(variants, models)
    write_json(config.STUDY / 'preparation.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'train', 'source-dev', 'calibrate',
        'evaluate', 'test', 'summarize', 'compare', 'review'))
    parser.add_argument('--models', nargs='+', choices=('all', *model_keys()), default=['t5_base'])
    parser.add_argument('--variants', nargs='+', choices=tuple(v.key for v in VARIANTS), default=list(DEFAULT_VARIANTS))
    parser.add_argument('--split', choices=('dev', 'test_id', 'test_ood'))
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or ('all' in args.models and len(args.models) > 1):
        parser.error('模型不能重复，all不能混用')
    if len(set(args.variants)) != len(args.variants):
        parser.error('消融不能重复')
    if args.mode in ('prepare', 'train', 'source-dev', 'calibrate', 'evaluate') and args.split not in (None, 'dev'):
        parser.error('准备／训练／源开发／校准／开发评价只能用dev')
    if args.mode == 'test' and args.split == 'dev':
        parser.error('test不能选择dev')
    models = list(model_keys()) if args.models == ['all'] else args.models
    variants = args.variants
    if args.mode == 'prepare':
        print(json.dumps(prepare(variants, models), ensure_ascii=False, indent=2))
        return
    if args.mode in ('train', 'source-dev'):
        seen = set()
        for key in variants:
            v = variant_for(key)
            if v.source in seen:
                continue
            seen.add(v.source)
            if args.mode == 'source-dev':
                print(evaluate(key, models, 'dev', source=True), flush=True)
                continue
            for model in models:
                if v.tracker:
                    source = source_runtime(key)
                    result = source.train(v.source, model, pilot=True)
                    if result.get('status') != 'stopped':
                        result = source.train(v.source, model)
                else:
                    result = config.source_module(key).train(v.source, model)
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
                if result.get('status') == 'stopped':
                    raise SystemExit(130)
        return
    if args.mode == 'calibrate':
        for key in variants:
            v = variant_for(key)
            for model in models:
                if is_new(key):
                    result = config.fit_calibration(key, model)
                elif key in ('main', 'no_calibration'):
                    from ..verify_multitask_calibrated.config import fit_calibration
                    result = fit_calibration(v.backend, model)
                else:
                    result = {'variant': key, 'calibration': 'not_applicable'}
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        reporting.index(variants, models)
        return
    splits = [args.split] if args.split else ['test_id', 'test_ood'] if args.mode == 'test' else ['dev']
    for split in splits:
        if args.mode in ('evaluate', 'test', 'review'):
            for key in variants:
                if args.mode == 'review':
                    v = variant_for(key)
                    with backend_runtime(key).active(v.backend):
                        result = evaluation.review(v.backend, split, models)
                else:
                    result = evaluate(key, models, split)
                print(result, flush=True)
        print(json.dumps(reporting.summarize(variants, models, split,
            require_complete=args.mode != 'summarize'), ensure_ascii=False, indent=2), flush=True)
