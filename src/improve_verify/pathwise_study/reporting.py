"""pathwise内部2×2消融、逐例复核和完整验证指标。"""
import csv

from baseline.common.training_config import read_json, write_json, sha256
from baseline.common.metrics import parse_verification_label
from improve_verify.coordinate_heads.targets import coordinate_metrics
from improve_verify.tracker_components.diagnostics import state_metrics, spatial_metrics
from improve_verify.pathwise_tracker.reporting import panel_metrics
from improve_verify.pathwise_study import METHOD, VARIANTS
from improve_verify.pathwise_study import config

PAIRS = (
    ('no_tracker', 'main', 'tracker_with_calibration'),
    ('no_tracker_no_calibration', 'no_calibration', 'tracker_without_calibration'),
    ('no_calibration', 'main', 'calibration_with_tracker'),
    ('no_tracker_no_calibration', 'no_tracker', 'calibration_without_tracker'),
)


def report_for(records, predictions, binding, fitted):
    panels, coordinates, states, spatial = {}, {}, {}, {}
    for panel in ('C140', 'G60', 'C_invalid80'):
        indices = [i for i, r in enumerate(records)
            if r['panel'] == ('C140' if panel == 'C_invalid80' else panel)
            and (panel != 'C_invalid80' or not parse_verification_label(r['target_text']).valid)]
        selected = [records[i] for i in indices]; chosen = [predictions[i] for i in indices]
        rows = [r['row'] for r in selected]
        cases = [{'sample_id': p['sample_id'], 'self_verification': {'detail': p['detail']}} for p in chosen]
        panels[panel] = panel_metrics(selected, chosen)
        coordinates[panel] = coordinate_metrics(rows, cases)
        if binding['tracker']:
            states[panel], spatial[panel] = state_metrics(rows, cases), spatial_metrics(rows, cases)
        else:
            states[panel] = {'applicable': False, 'reason': 'no_tracker没有递推状态'}
            spatial[panel] = {'applicable': False, 'reason': 'no_tracker移除了空间分支'}
    return {'method': METHOD, 'model': binding['model'], 'variant': binding['variant'],
        'split': binding['split'], 'fingerprint': binding['fingerprint'], 'count': len(records),
        'independent_records': 200, 'tracker': binding['tracker'], 'calibrated': binding['calibrated'],
        'panels': panels, 'coordinate_diagnostics': coordinates, 'state_diagnostics': states,
        'spatial_auxiliary_diagnostics': spatial,
        'calibration': {'enabled': binding['calibrated'], 'fingerprint': binding['calibration'],
            'biases': binding['biases'], 'fit_split': 'dev' if fitted else None,
            'fit_records': 200 if fitted else 0,
            'fitted_on_reported_split': bool(fitted and binding['split'] == 'dev'),
            'development_oof': fitted['calibration']['development_oof'] if fitted else None},
        'scope': {'verification_only': True, 'repair_candidates_used': False,
            'repair_evaluation': False, 'new_prompt_facts': False, 'coordinate_supervision_retained': True,
            'executor_used_in_prediction': False, 'same_pathwise_diagnostic_loss_in_all_variants': True},
        'protocol': {'C140': 140, 'C_valid': 60, 'C_invalid': 80, 'G60': 60,
            'G60_shared_between_tests': True, 'tests_previously_inspected': True,
            'fresh_blind_test': False, 'checkpoint': 'fixed_third_epoch_latest'},
        'sources': binding['sources']}


def paired(model, split, left, right):
    panels = {}
    for panel in ('C140', 'G60'):
        gains = {k: [] for k in ('classification_gained', 'classification_lost', 'joint_gained', 'joint_lost')}
        for item in config.verification_rows(model, split)[0]:
            if item['panel'] != panel:
                continue
            row = item['row']; sid = row['sample_id']
            texts = [read_json(config.RESULTS/model/split/v/'cases'/f'{sid}.json')['prediction']['text']
                     for v in (left, right)]
            truth = parse_verification_label(row['target_text'])
            correct = [parse_verification_label(text).valid == truth.valid for text in texts]
            joint = [not truth.valid and text == row['target_text'] for text in texts]
            for name, flags in [('classification', correct), ('joint', joint)]:
                if flags[1] and not flags[0]:
                    gains[name+'_gained'].append(sid)
                if flags[0] and not flags[1]:
                    gains[name+'_lost'].append(sid)
        panels[panel] = {**gains,
            'classification_net': len(gains['classification_gained'])-len(gains['classification_lost']),
            'joint_net': len(gains['joint_gained'])-len(gains['joint_lost'])}
    return {'left': left, 'right': right, 'direction': 'right_minus_left', 'panels': panels}


def summarize(models, variants, split):
    summary = {'method': METHOD, 'split': split, 'models': {}, 'complete': True,
        'ablation_effects': {}, 'scope': 'verification_only_C140_and_original_G60',
        'comparison_scope': 'within_pathwise_tracker_x_calibration_only'}
    flat, errors = [], []
    for model in models:
        entries = summary['models'][model] = {}
        for variant in variants:
            path = config.RESULTS/model/split/variant/'summary.json'
            if not path.exists():
                summary['complete'] = False; entries[variant] = {'status': 'pending'}
                continue
            report = read_json(path)
            if report['sources'] != config.sources():
                raise ValueError('请在当前源码下完成评价，再汇总')
            entries[variant] = {'status': 'complete', 'report_sha256': sha256(path), 'report': report}
            for panel, m in report['panels'].items():
                flat.append({'model': model, 'variant': variant, 'panel': panel, 'tracker': report['tracker'],
                    'calibrated': report['calibrated'], **{k: m[k] for k in (
                    'count', 'valid_count', 'invalid_count', 'correct_classification_count', 'classification_accuracy',
                    'macro_f1', 'valid_false_invalid_count', 'valid_false_invalid_rate', 'invalid_detected_count',
                    'invalid_detection_recall', 'first_error_localization_count', 'first_error_localization_accuracy',
                    'error_type_count', 'error_type_accuracy', 'joint_diagnosis_count', 'joint_diagnosis_accuracy',
                    'interface_failure_count')}})
                for reason, values in m['by_reason'].items():
                    errors.append({'model': model, 'variant': variant, 'panel': panel, 'reason': reason, **values})
        effects = summary['ablation_effects'][model] = {}
        for left, right, label in PAIRS:
            if all(entries.get(v, {}).get('status') == 'complete' for v in (left, right)):
                effects[label] = paired(model, split, left, right)
        if all(entries.get(v, {}).get('status') == 'complete' for v in VARIANTS):
            interaction = {}
            for panel in ('C140', 'G60'):
                interaction[panel] = {key: sum(sign*entries[v]['report']['panels'][panel][key]
                    for v, sign in [('main', 1), ('no_tracker', -1), ('no_calibration', -1),
                                    ('no_tracker_no_calibration', 1)])
                    for key in ('correct_classification_count', 'joint_diagnosis_count', 'macro_f1')}
            effects['interaction'] = {'formula': 'main-no_tracker-no_calibration+neither', 'panels': interaction}
    write_json(config.RESULTS/f'summary_{split}.json', summary)
    for name, rows in [('verification', flat), ('by_error', errors)]:
        if rows:
            with (config.RESULTS/f'{name}_{split}.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
    return summary


def review(models, variants, split):
    from improve_verify.pathwise_study.runtime import evaluate
    count = 0
    for model in models:
        for variant in variants:
            before = read_json(config.RESULTS/model/split/variant/'summary.json')
            if evaluate(model, variant, split) != before:
                raise ValueError('逐例CPU重放与保存指标不符')
            count += before['count']
    result = {'status': 'passed', 'models': models, 'variants': variants, 'split': split,
        'verification_predictions_replayed': count, 'gpu_calls': 0, 'repair_calls': 0}
    write_json(config.RESULTS/f'review_{split}.json', result)
    return result
