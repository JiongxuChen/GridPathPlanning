"""验证专用逐例指标、新旧损失配对比较和CPU重放。"""
import csv
from collections import Counter

from ..training_config import read_json, write_json, sha256
from ..metrics import parse_verification_label
from ..planning.verification import metrics
from ..coordinate_verifier.targets import coordinate_metrics
from ..verify_multitask_tracker.runtime import state_metrics
from . import METHOD, VARIANTS
from . import config


def panel_metrics(records, predictions):
    rows = [r['row'] for r in records]
    result = metrics(rows, predictions)
    valid = [(r, p) for r, p in zip(records, predictions, strict=True)
             if parse_verification_label(r['target_text']).valid]
    invalid = [(r, p) for r, p in zip(records, predictions, strict=True)
               if not parse_verification_label(r['target_text']).valid]
    fps = [(r, p) for r, p in valid if p['prediction']['text'] != 'valid']
    false_reasons = Counter(parse_verification_label(p['prediction']['text']).reason.value for _, p in fps)
    result['valid_false_invalid_count'] = len(fps)
    result['valid_false_invalid_rate'] = len(fps)/len(valid) if valid else None
    result['valid_false_invalid_by_reason'] = dict(false_reasons)
    result['invalid_detected_count'] = sum(p['prediction']['text'] != 'valid' for _, p in invalid)
    result['invalid_detection_recall'] = result['invalid_detected_count']/len(invalid) if invalid else None
    errors = Counter()
    for row, pred in invalid:
        truth = parse_verification_label(row['target_text']); guess = parse_verification_label(pred['prediction']['text'])
        if guess.valid:
            errors['missed_invalid'] += 1
        elif guess.step < truth.step:
            errors['premature_error'] += 1
        elif guess.step > truth.step:
            errors['late_error'] += 1
        elif guess.reason != truth.reason:
            errors['right_step_wrong_type'] += 1
        else:
            errors['joint_correct'] += 1
    result['invalid_diagnosis_outcomes'] = dict(errors)
    for name, predicate in (
        ('hard_invalid', lambda r: not parse_verification_label(r['target_text']).valid
         and bool(r['row'].get('unchecked_endpoint_is_goal'))),
        ('ordinary_invalid', lambda r: not parse_verification_label(r['target_text']).valid
         and not bool(r['row'].get('unchecked_endpoint_is_goal'))),
        ('valid_shortest', lambda r: parse_verification_label(r['target_text']).valid
         and len(r['row']['candidate_plan']) == r['row']['shortest_distance']),
        ('valid_nonoptimal', lambda r: parse_verification_label(r['target_text']).valid
         and len(r['row']['candidate_plan']) != r['row']['shortest_distance'])):
        if name in ('hard_invalid', 'ordinary_invalid') and any(r['panel'] != 'C140' for r in records):
            result[name] = {'count': 0, 'applicable': False, 'reason': '原G候选没有受控扰动硬度标签'}
            continue
        indices = [i for i, r in enumerate(records) if predicate(r)]
        result[name] = metrics([rows[i] for i in indices], [predictions[i] for i in indices]) if indices else {'count': 0}
    return result


def report_for(records, predictions, binding, fitted):
    panels, coordinates, states = {}, {}, {}
    for panel in ('C140', 'G60', 'C_invalid80'):
        indices = [i for i,r in enumerate(records) if r['panel'] == ('C140' if panel=='C_invalid80' else panel)
                   and (panel!='C_invalid80' or not parse_verification_label(r['target_text']).valid)]
        selected = [records[i] for i in indices]; chosen = [predictions[i] for i in indices]
        panels[panel] = panel_metrics(selected, chosen)
        cases = [{'sample_id': p['sample_id'], 'self_verification': {'detail': p['detail']}} for p in chosen]
        coordinates[panel] = coordinate_metrics([r['row'] for r in selected], cases)
        states[panel] = state_metrics([r['row'] for r in selected], cases)
    return {'method': METHOD, 'model': binding['model'], 'variant': binding['variant'],
        'split': binding['split'], 'fingerprint': binding['fingerprint'], 'count': len(records),
        'independent_records': 200, 'panels': panels,
        'coordinate_diagnostics': coordinates, 'state_diagnostics': states,
        'calibration': {'fingerprint': fitted['fingerprint'], 'biases': binding['biases'],
                        'fit_split': 'dev', 'fit_records': 200,
                        'fitted_on_reported_split': binding['split']=='dev',
                        'development_oof': fitted['calibration']['development_oof']},
        'scope': {'verification_only': True, 'repair_candidates_used': False,
                  'repair_evaluation': False, 'new_prompt_facts': False,
                  'coordinate_supervision_retained': True, 'executor_used_in_prediction': False},
        'protocol': {'C140': 140, 'C_valid': 60, 'C_invalid': 80, 'G60': 60,
                     'G60_shared_between_tests': True, 'tests_previously_inspected': True,
                     'fresh_blind_test': False, 'checkpoint': 'fixed_third_epoch_latest'},
        'sources': binding['sources']}


def _paired(model, split, left, right):
    panels = {}
    for panel in ('C140', 'G60'):
        gains = {k: [] for k in ('classification_gained', 'classification_lost', 'joint_gained', 'joint_lost')}
        for item in config.verification_rows(model, split)[0]:
            if item['panel'] != panel:
                continue
            row = item['row']; sid = row['sample_id']; texts = []
            for variant in (left, right):
                p = read_json(config.RESULTS/model/split/variant/'cases'/f'{sid}.json')
                texts.append(p['prediction']['text'])
            truth = parse_verification_label(row['target_text']); parsed = [parse_verification_label(t) for t in texts]
            correct = [p.valid == truth.valid for p in parsed]
            joint = [not truth.valid and texts[i] == row['target_text'] for i in range(2)]
            for name, flags in [('classification', correct), ('joint', joint)]:
                if flags[1] and not flags[0]: gains[name+'_gained'].append(sid)
                if flags[0] and not flags[1]: gains[name+'_lost'].append(sid)
        panels[panel] = {**gains,
            'classification_net': len(gains['classification_gained'])-len(gains['classification_lost']),
            'joint_net': len(gains['joint_gained'])-len(gains['joint_lost'])}
    return panels


def summarize(models, variants, split):
    summary = {'method': METHOD, 'split': split, 'models': {}, 'complete': True,
               'comparison': {}, 'scope': 'verification_only_C140_and_original_G60'}
    flat, by_error = [], []
    for model in models:
        summary['models'][model] = {}
        for variant in variants:
            path = config.RESULTS/model/split/variant/'summary.json'
            if not path.exists():
                summary['complete'] = False
                summary['models'][model][variant] = {'status': 'pending'}
                continue
            report = read_json(path)
            summary['models'][model][variant] = {'status': 'complete', 'report_sha256': sha256(path), 'report': report}
            for panel, m in report['panels'].items():
                flat.append({'model': model, 'variant': variant, 'panel': panel, **{k: m[k] for k in (
                    'count', 'valid_count', 'invalid_count', 'correct_classification_count', 'classification_accuracy',
                    'macro_f1', 'valid_false_invalid_count', 'valid_false_invalid_rate', 'invalid_detected_count',
                    'invalid_detection_recall', 'first_error_localization_count', 'first_error_localization_accuracy',
                    'error_type_count', 'error_type_accuracy', 'joint_diagnosis_count', 'joint_diagnosis_accuracy',
                    'interface_failure_count')}})
                for reason, values in m['by_reason'].items():
                    by_error.append({'model': model, 'variant': variant, 'panel': panel, 'reason': reason, **values})
        for left, right in [('original_local', 'balanced_local')]:
            if all(summary['models'][model].get(v, {}).get('status')=='complete' for v in (left, right)):
                summary['comparison'].setdefault(model, {})[left+'_vs_'+right] = _paired(model, split, left, right)
    write_json(config.RESULTS/f'summary_{split}.json', summary)
    for name, rows in [('verification', flat), ('by_error', by_error)]:
        if not rows:
            continue
        path = config.RESULTS/f'{name}_{split}.csv'
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return summary


def review(models, variants, split):
    from .runtime import evaluate
    count = 0
    for model in models:
        for variant in variants:
            path = config.RESULTS/model/split/variant/'summary.json'
            before = read_json(path)
            after = evaluate(model, variant, split)
            if after != before:
                raise ValueError('CPU重放指标不符')
            count += after['count']
    result = {'status': 'passed', 'split': split, 'models': models, 'variants': variants,
              'verification_predictions_replayed': count, 'gpu_calls': 0, 'repair_calls': 0}
    write_json(config.RESULTS/f'review_{split}.json', result)
    return result

