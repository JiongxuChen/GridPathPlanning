#!/usr/bin/env python3
"""CPU汇总已有逐项指标；最终配置的排序只读取开发集，不启动模型。"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/comparison'
SPLITS = ('dev', 'test_id', 'test_ood')
NAMES = {'dev': '开发', 'test_id': '单错测试', 'test_ood': '双错测试'}
BASE = ROOT / 'results/baseline'
VERIFY = ROOT / 'results/improvement_verify_multitask_pathwise'
REPAIR = ROOT / 'results/improvement_repair_iterative_after_multitask_pathwise'

def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))

def one(rows, **where):
    found = [r for r in rows if all(r.get(k) == v for k, v in where.items())]
    if len(found) != 1:
        raise ValueError(f'指标行不唯一：{where}, {len(found)}')
    return found[0]

def number(row, key):
    value = row.get(key)
    return float(value) if value not in ('', None) else None

def count(row, key):
    value = number(row, key)
    return int(value) if value is not None else None

def fraction(row, key, denominator='count'):
    value = count(row, key)
    return f'{value}/{count(row, denominator)}' if value is not None else '—'

def percent(value):
    return f'{value * 100:.2f}%' if value is not None else '—'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def select_development(model, rows):
    """这里只接收开发指标；反馈类型不是可搜索的优胜配置。"""
    scored = []
    for variant in ('single3', 'single6', 'iterative3'):
        for strategy in ('grammar', 'hard'):
            g = one(rows, model=model, panel='generated', feedback='self', variant=variant, strategy=strategy)
            c = one(rows, model=model, panel='controlled_repair', feedback='self', variant=variant, strategy=strategy)
            rounds, candidates = {'single3': (1, 3), 'single6': (1, 6), 'iterative3': (2, 3)}[variant]
            score = [count(g, 'success_count'), count(c, 'repair_success_count'),
                     count(g, 'optimal_success_count'), -rounds*candidates, -rounds]
            scored.append({'variant': variant, 'strategy': strategy, 'feedback': 'self',
                           'G_success': score[0], 'C80_repaired': score[1], 'G_optimal': score[2],
                           'maximum_candidates': rounds*candidates, 'score': score})
    scored.sort(key=lambda r: (r['score'], r['variant'], r['strategy']), reverse=True)
    return {'selected': scored[0], 'candidates': scored,
            'rule': '按开发G60成功数、开发C80修复数、开发G60最优成功数依次降序；平分偏好更少最大候选和更少轮次',
            'feedback_policy': '模型反馈是研究主线；执行器反馈为同配置对照，不参与选优',
            'scope': '对现有开发结果补充可复核的选择说明，不声称该排序规则已在首次测试前预注册',
            'test_results_used_for_ranking': False}

def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    primary = json.loads((ROOT/'configs/baseline/primary_model.json').read_text())
    model = primary['selected']['model']
    assert model == 't5_base'
    # Freeze the development-only decision before loading any test metrics.
    selection = select_development(model, read(REPAIR/'metrics_dev.csv'))
    decision = {'primary_model': model, 'baseline_selection': primary, 'repair_selection': selection,
                'evidence': {str(p.relative_to(ROOT)): sha(p) for p in
                             (ROOT/'configs/baseline/primary_model.json', BASE/'metrics_dev.csv',
                              BASE/'verification_dev.csv', REPAIR/'metrics_dev.csv')},
                'new_inference_calls': 0}
    (OUTPUT/'selection.json').write_text(json.dumps(decision, ensure_ascii=False, indent=2)+'\n')
    final = selection['selected']
    assert (final['variant'], final['strategy']) == ('iterative3', 'hard')
    combined, verification = [], []
    routes = [('直接生成', None, 'offline_scoring', 'direct')]
    routes += [(f'基线/{f}/{m}', None, f, m) for f in ('self', 'executor') for m in ('prompt', 'prefix')]
    routes += [(f'改进/self/{v}/hard', v, 'self', 'hard') for v in ('single3', 'single6', 'iterative3')]
    routes += [('改进/executor/iterative3/hard', 'iterative3', 'executor', 'hard')]
    for split in SPLITS:
        base, repair = read(BASE/f'metrics_{split}.csv'), read(REPAIR/f'metrics_{split}.csv')
        for label, variant, feedback, method in routes:
            if variant is None:
                g = one(base, model=model, panel='generated', verifier=feedback, method=method)
                c = None if method == 'direct' else one(base, model=model, panel='controlled_repair', verifier=feedback, method=method)
            else:
                g = one(repair, model=model, panel='generated', feedback=feedback, variant=variant, strategy=method)
                c = one(repair, model=model, panel='controlled_repair', feedback=feedback, variant=variant, strategy=method)
            assert count(g, 'count') == 60 and (c is None or count(c, 'count') == 80)
            combined.append({'model': model, 'split': split, 'route': label,
                'G_count': 60, 'G_success': count(g, 'success_count'), 'G_success_rate': number(g, 'success_rate'),
                'G_feasible': count(g, 'feasible_count'), 'G_feasibility': number(g, 'feasibility'),
                'G_optimal': count(g, 'optimal_success_count'), 'G_optimal_success_rate': number(g, 'optimal_success_rate'),
                'G_original_invalid': count(g, 'original_invalid_count'), 'G_repaired': count(g, 'repair_success_count'),
                'G_valid_destroyed': count(g, 'valid_destruction_count'), 'C_invalid_count': 80 if c else None,
                'C_repaired': count(c, 'repair_success_count') if c else None,
                'C_repair_rate': number(c, 'repair_success_rate') if c else None,
                'C_feasibility': number(c, 'feasibility') if c else None,
                'C_optimal_success_rate': number(c, 'optimal_success_rate') if c else None})
        bv, iv = read(BASE/f'verification_{split}.csv'), read(VERIFY/f'verification_{split}.csv')
        for label, rows, Ckey, Gkey, query in [
            ('基线模型验证', bv, 'fixed_C140', 'generated', {'model': model, 'verifier': 'self'}),
            ('pathwise完整验证', iv, 'C140', 'G60', {'model': model, 'variant': 'main'})]:
            c, g = one(rows, panel=Ckey, **query), one(rows, panel=Gkey, **query)
            verification.append({'split': split, 'method': label, 'C_count': count(c, 'count'),
                'C_macro_f1': number(c, 'macro_f1'), 'C_localized': count(c, 'first_error_localization_count'),
                'C_type_correct': count(c, 'error_type_count'), 'C_joint': count(c, 'joint_diagnosis_count'),
                'G_correct': count(g, 'correct_classification_count'), 'G_macro_f1': number(g, 'macro_f1'),
                'G_joint': count(g, 'joint_diagnosis_count'), 'G_invalid': count(g, 'invalid_count')})
    for name, rows in [('pipeline', combined), ('verification', verification)]:
        with (OUTPUT/f'{name}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return combined, verification, decision

if __name__ == '__main__':
    pipeline, verification, decision = build()
    print(f'已汇总{len(pipeline)}条流程对照、{len(verification)}条验证对照；仅CPU读取已有指标。')
