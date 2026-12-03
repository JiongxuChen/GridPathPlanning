"""独立验证提升：新旧损失两组对照，保留原四偏置校准。"""
import argparse
import json

from ..training_config import model_keys, read_json, write_json, sha256
from . import METHOD, VARIANTS, SPLITS
from . import config, runtime, reporting


def prepare(models):
    status = {'method': METHOD, 'gpu_calls': 0, 'real_calibration_fit': False,
              'existing_artifacts_modified': False, 'models': {}}
    config.recipe()
    for model in models:
        cfg = config.config_for(model)
        train = config.frozen_rows('train_verify')
        rows, _ = config.verification_rows(model, 'dev')
        _, _, identity = config.source_model(model, 'original')
        original_raw = config.ROOT/f'results/{runtime.ORIGINAL}/{model}/dev/summary.json'
        if not original_raw.exists():
            raise FileNotFoundError('先按improvement_verify_multitask_v3完成所选模型源开发预测')
        existing = config.ROOT/cfg['run_directory']/'completed.json'
        status['models'][model] = {'train_verify_records': len(train), 'max_updates': cfg['max_updates'],
            'max_record_exposures': 3000, 'development_records': len(rows), 'train_generate_records_reused': 3000,
            'new_generation_updates': 0, 'new_repair_records': 0, 'coordinate_auxiliary_weight': .5,
            'original_V': identity['V'], 'balanced_network': 'complete' if existing.exists() else 'needs_training',
            'local_models_only': True}
    status['gpu_budget_used_hours'] = sum(e['wall_seconds'] for e in read_json(config.baseline.LEDGER)['entries'])/3600
    write_json(config.RESULTS/'preflight.json', status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'train', 'source-dev', 'calibrate', 'evaluate', 'test', 'review', 'summarize'))
    parser.add_argument('--models', nargs='+', choices=('all', *model_keys()), default=['t5_base'])
    parser.add_argument('--variants', nargs='+', choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument('--split', choices=SPLITS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--min-free-gib', type=float, default=4.)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or ('all' in args.models and len(args.models)>1):
        parser.error('模型不能重复，all不能混用')
    if len(set(args.variants)) != len(args.variants):
        parser.error('配置不能重复')
    models = list(model_keys()) if args.models == ['all'] else args.models
    variants = args.variants
    networks = list(dict.fromkeys(VARIANTS[v][0] for v in variants))
    if args.mode not in ('test', 'review', 'summarize') and args.split not in (None, 'dev'):
        parser.error('训练/开发/校准不接受测试分区')
    if args.mode == 'test' and args.split == 'dev':
        parser.error('test不能接受dev')
    def show(value):
        print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
    if args.mode == 'prepare':
        show(prepare(models)); return
    if args.mode == 'train':
        if 'balanced' in networks:
            from .training import run
            for model in models:
                show(run(model, args.device, args.min_free_gib))
        else:
            show({'new_training_updates': 0, 'reason': 'original网络只读复用'})
        return
    if args.mode == 'source-dev':
        for model in models:
            for network in networks:
                show(runtime.run_source(model, network, 'dev', args.device, args.min_free_gib))
        return
    if args.mode == 'calibrate':
        for model in models:
            for network in networks:
                value = runtime.fit(model, network)
                show({'model': model, 'network': network, 'fingerprint': value['fingerprint'],
                      'biases': value['calibration']['local']['biases'],
                      'development_oof': value['calibration']['development_oof']['metrics']})
        return
    splits = [args.split] if args.split else ['test_id', 'test_ood'] if args.mode=='test' else ['dev']
    if args.mode == 'test':
        runtime.begin_tests(models, variants)
    for split in splits:
        if args.mode in ('evaluate', 'test'):
            if args.mode == 'test':
                for model in models:
                    for network in networks:
                        show(runtime.run_source(model, network, split, args.device, args.min_free_gib))
            for model in models:
                for variant in variants:
                    report = runtime.evaluate(model, variant, split)
                    show({'model': model, 'variant': variant, 'split': split,
                          'C140_macro_f1': report['panels']['C140']['macro_f1'],
                          'G60_macro_f1': report['panels']['G60']['macro_f1']})
        if args.mode in ('evaluate', 'test', 'review'):
            show(reporting.review(models, variants, split))
        if args.mode in ('evaluate', 'test', 'summarize'):
            summary = reporting.summarize(models, variants, split)
            show({'summary_complete': summary['complete'], 'split': split,
                  'path': str((config.RESULTS/f'summary_{split}.json').relative_to(config.ROOT))})
        if args.mode == 'evaluate':
            runtime.freeze_development(models, variants)

