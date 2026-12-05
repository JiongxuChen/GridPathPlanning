"""仅用开发200记录拟合原四偏置；逐步argmax并返回最早模型错误。"""
import math
from collections import Counter

from baseline.common.training_config import digest
from baseline.common.metrics import aggregate_verification_metrics, parse_verification_label
from baseline.planning.protocol import aggregate
from improve_verify.local_calibration import fit as fit_local

ERRORS = (1, 2, 3, 5)


def margins(probabilities, biases):
    if len(biases) != 4 or any(not math.isfinite(b) or abs(b) >= 100 for b in biases):
        raise ValueError('需四个有限偏置')
    result = []
    for step, p in enumerate(probabilities):
        if (len(p) != 6 or any(not math.isfinite(x) or x < 0 for x in p)
                or abs(sum(p)-1) > 1e-5):
            raise ValueError('六类概率不合法')
        end = step == len(probabilities)-1
        base = 4 if end else 0
        tags = (5,) if end else (1, 2, 3)
        values = [(tag, math.log(max(p[tag], 1e-30)) - math.log(max(p[base], 1e-30))
                   - biases[ERRORS.index(tag)]) for tag in tags]
        # 平局保持原argmax的小类别编号；与正常类别同分时保持continue/valid_end。
        result.append(max(values, key=lambda pair: (pair[1], -pair[0])))
    if not result:
        raise ValueError('缺少END')
    return result


def decode(probabilities, biases):
    values = margins(probabilities, biases)
    tags = [tag if score > 0. else (4 if i == len(values)-1 else 0)
            for i, (tag, score) in enumerate(values)]
    return tags, aggregate(tags, len(tags)-1)


def calibrated_probabilities(probabilities, biases):
    """保存实际判定所用的局部softmax；不是整条路径的后验概率。"""
    margins(probabilities, biases)  # 同样的输入合法性检查。
    result = []
    for i, p in enumerate(probabilities):
        end = i == len(probabilities)-1
        allowed = (4, 5) if end else (0, 1, 2, 3)
        scores = {tag: math.log(max(p[tag], 1e-30))
                  - (biases[ERRORS.index(tag)] if tag in ERRORS else 0.) for tag in allowed}
        peak = max(scores.values())
        weights = {tag: math.exp(value-peak) for tag, value in scores.items()}
        denominator = sum(weights.values())
        result.append([weights.get(tag, 0.)/denominator for tag in range(6)])
    return result


def validate_development(records):
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('开发记录为空或ID重复')
    for row in records:
        if row['split'] != 'dev':
            raise ValueError('校准只能读取开发集，禁止测试拟合')
        if len(row['labels']) != len(row['probabilities']):
            raise ValueError('监督与分数长度不符')
        if parse_verification_label(row['target_text']) is None:
            raise ValueError('开发目标格式非法')


def out_of_fold(records, folds=5):
    """每折仅重新拟合原四偏置；留出标签不进入任何拟合。

    环境ID分组固定分折。它是开发集内的稳健性诊断，不能当成独立测试。
    """
    validate_development(records)
    group_ids = sorted({r['environment_id'] for r in records}, key=lambda x: digest([42, x]))
    group_fold = {key: i % folds for i, key in enumerate(group_ids)}
    predictions, reports = {}, []
    for fold in range(folds):
        train = [r for r in records if group_fold[r['environment_id']] != fold]
        held = [r for r in records if group_fold[r['environment_id']] == fold]
        if not train or not held:
            raise ValueError('开发交叉诊断分折为空')
        fitted = fit_local(train)
        for row in held:
            predictions[row['sample_id']] = decode(row['probabilities'], fitted['biases'])[1]
        reports.append({'fold': fold, 'fit_count': len(train), 'held_count': len(held),
                        'fit_ids': [r['sample_id'] for r in train],
                        'held_ids': [r['sample_id'] for r in held],
                        'biases': fitted['biases']})
    truth = [r['target_text'] for r in records]
    result = {'folds': folds, 'grouping': 'environment_id_seed42_hash_order_round_robin',
        'records': len(records), 'fold_reports': reports,
        'metrics': aggregate_verification_metrics(truth, [predictions[r['sample_id']] for r in records]),
        'new_independent_records': 0, 'used_for_test_selection': False}
    result['panels'] = {}
    for panel in ('C140', 'G60'):
        selected = [r for r in records if r['panel'] == panel]
        result['panels'][panel] = aggregate_verification_metrics(
            [r['target_text'] for r in selected], [predictions[r['sample_id']] for r in selected])
    return result


def fit(records, folds=5):
    validate_development(records)
    if Counter(r['panel'] for r in records) != {'C140': 140, 'G60': 60}:
        raise ValueError('正式拟合必须严格复用原开发C140+G60共200记录')
    if len({r['environment_id'] for r in records}) != 200:
        raise ValueError('开发集需200独立环境对应的记录')
    c = [r for r in records if r['panel']=='C140']
    counts = Counter('valid' if (p:=parse_verification_label(r['target_text'])).valid else p.reason.value for r in c)
    if counts != {'valid':60, 'obstacle_collision':20, 'out_of_bounds':20,
                  'invalid_action_token':20, 'goal_not_reached':20}:
        raise ValueError('C140必须为60有效＋四错误各20')
    local = fit_local(records)
    return {'local': local, 'development_oof': out_of_fold(records, folds)}

