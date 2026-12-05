"""独立pathwise方法的tracker × calibration四组消融。"""
import argparse
import json

from baseline.common.training_config import model_keys, read_json, write_json
from improve_verify.pathwise_study import METHOD, VARIANTS, SPLITS
from improve_verify.pathwise_study import config, runtime, reporting


def prepare(models):
    config.recipe()
    status = {'method': METHOD, 'models': {}, 'gpu_calls': 0, 'calibration_fit': False,
        'new_generation_updates': 0, 'repair_evaluation': False,
        'comparison_scope': 'within_pathwise_tracker_x_calibration_only'}
    for model in models:
        cfg, train, dev, _ = config.training_binding(model)
        networks = {}
        for network, directory in [('tracker', config.ROOT/config.frozen.config_for(model)['run_directory']),
                                   ('no_tracker', config.ROOT/cfg['run_directory'])]:
            if (directory/'completed.json').exists():
                _, _, source = config.source_model(model, network)
                networks[network] = {'status': 'complete', 'training_fingerprint': source['V']}
            else:
                networks[network] = {'status': 'needs_training'}
        status['models'][model] = {'networks': networks, 'V_records': len(train), 'development_records': len(dev),
            'training_records_total': 4000, 'max_updates_per_network': cfg['max_updates'],
            'max_record_exposures_per_network': 3000, 'four_decodings_from_two_networks': True,
            'coordinate_auxiliary_in_all_variants': .5}
    ledger = read_json(config.frozen.baseline.LEDGER)
    status['gpu_budget_used_hours'] = sum(e['wall_seconds'] for e in ledger['entries'])/3600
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
    if len(set(args.models)) != len(args.models) or ('all' in args.models and len(args.models) > 1):
        parser.error('模型不能重复，all不能与具体模型混用')
    if len(set(args.variants)) != len(args.variants):
        parser.error('消融不能重复')
    if args.mode not in ('test', 'review', 'summarize') and args.split not in (None, 'dev'):
        parser.error('训练/开发/校准不能使用测试分区')
    if args.mode == 'test' and args.split == 'dev':
        parser.error('test不能使用开发分区')
    models = list(model_keys()) if args.models == ['all'] else args.models
    variants = args.variants
    networks = list(dict.fromkeys(VARIANTS[v].network for v in variants))
    def show(value):
        print(json.dumps(value, ensure_ascii=False, indent=2), flush=True)
    if args.mode == 'prepare':
        show(prepare(models)); return
    if args.mode == 'train':
        for model in models:
            for network in networks:
                if network == 'tracker':
                    from improve_verify.pathwise_tracker.training import run
                else:
                    from improve_verify.pathwise_study.training import run
                result = run(model, args.device, args.min_free_gib)
                show({'model': model, 'network': network, **result})
                if result['status'] != 'complete':
                    raise SystemExit(75)
        return
    if args.mode == 'source-dev':
        for model in models:
            for network in networks:
                show(runtime.run_source(model, network, 'dev', args.device, args.min_free_gib))
        return
    if args.mode == 'calibrate':
        for model in models:
            for network in dict.fromkeys(VARIANTS[v].network for v in variants if VARIANTS[v].calibrated):
                result = runtime.fit(model, network)
                show({'model': model, 'network': network,
                    'biases': result['calibration']['local']['biases'],
                    'development_oof': result['calibration']['development_oof']['metrics']})
        return
    splits = [args.split] if args.split else ['test_id', 'test_ood'] if args.mode == 'test' else ['dev']
    if args.mode == 'test':
        config.begin_tests(models, variants)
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
            show({'split': split, 'summary_complete': summary['complete'],
                  'summary': str((config.RESULTS/f'summary_{split}.json').relative_to(config.ROOT))})
        if args.mode == 'evaluate':
            config.freeze_development(models, variants)
