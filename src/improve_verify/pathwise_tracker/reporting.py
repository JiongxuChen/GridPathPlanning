"""原候选验证的分面指标。"""
from collections import Counter
from baseline.common.metrics import parse_verification_label
from baseline.planning.verification import metrics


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
