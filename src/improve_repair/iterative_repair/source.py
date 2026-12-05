from baseline.common.provenance import dataset_identity
"""只读baseline v3原G与pathwise main预测；不依赖其他修复实验。"""
from copy import deepcopy
from dataclasses import asdict

from baseline import config as baseline
from baseline.data import ROOT, MANIFEST, SPLITS
from baseline.support.feedback import verification_report
from baseline.common.data_schema import grid_from_record
from baseline.common.inference import Prediction, score_path
from baseline.planning.protocol import actions_of
from baseline.common.metrics import parse_verification_label
from baseline.common.training_config import read_json, sha256, digest
from improve_verify.pathwise_study import config as pathwise, runtime
from improve_repair.iterative_repair import METHOD, SOURCE


def main_binding(model, split):
    """逐例重建冻结pathwise main的身份与解码，不写回来源。"""
    records, identity = runtime.raw_records(model, 'tracker', split)
    fitted = runtime.load_calibration(model, 'tracker', identity)
    biases = fitted['calibration']['local']['biases']
    payload = {'method': SOURCE, 'model': model, 'variant': 'main', 'split': split,
        'tracker': True, 'calibrated': True, 'raw_identity': identity['fingerprint'],
        'raw_cases': {r['sample_id']: r['source_case_sha256'] for r in records},
        'calibration': fitted['fingerprint'], 'biases': biases,
        'sources': pathwise.sources(), 'dataset': dataset_identity(MANIFEST)}
    from baseline.common.provenance import artifact
    expected=artifact(f'eval:pathwise:{model}:{split}:main',{'fingerprint':digest(payload),**payload})
    root = pathwise.RESULTS/model/split/'main'
    if read_json(root/'binding.json') != expected:
        raise ValueError('需要同模型、同数据与校准身份的pathwise main评价')
    report = read_json(root/'summary.json')
    if (report['fingerprint'] != expected['fingerprint'] or report['count'] != 200
            or report['sources'] != pathwise.sources() or report['model'] != model
            or report['split'] != split or report['variant'] != 'main'):
        raise ValueError('pathwise main源汇总不完整或身份不符')
    cases = {}; files = [root/'binding.json', root/'summary.json', runtime.calibration_path(model, 'tracker')]
    for record in records:
        path = root/'cases'/f'{record["sample_id"]}.json'
        predicted = runtime.prediction_for(record, biases)
        value = {'fingerprint': expected['fingerprint'], 'panel': record['panel'],
                 'row_digest': digest(record['row']), **predicted}
        if read_json(path) != value:
            raise ValueError('pathwise main逐例解码与冻结源分数不符')
        cases[record['sample_id']] = value
        files.append(path)
    return records, identity, fitted, cases, expected, files


def collision_report(G, cases):
    """原自然碰撞的离线诊断；修复计数由实际路线报告填入。"""
    from baseline.evaluation import _endpoint_goal
    pairs = [(row, cases[row['sample_id']]) for row in G
             if cases[row['sample_id']]['initial_scoring']['execution']['error_reason'] == 'obstacle_collision']
    reports = {}
    for name, selected in [('all_collisions', pairs), ('endpoint_at_goal_collisions',
            [(r, c) for r, c in pairs if _endpoint_goal(r, c)])]:
        detected = localized = joint = 0; missed = []
        for _, c in selected:
            truth = parse_verification_label(c['executor_feedback'])
            pred = parse_verification_label(c['self_verification']['effective_label'])
            positive = pred is not None and not pred.valid
            detected += positive
            localized += positive and pred.step == truth.step
            joint += positive and pred.step == truth.step and pred.reason == truth.reason
            if not positive:
                missed.append(c['sample_id'])
        n = len(selected)
        reports[name] = dict(count=n, detected=detected, localized=localized, joint_correct=joint,
            invalid_recall=detected/n if n else None, localization_accuracy=localized/n if n else None,
            joint_accuracy=joint/n if n else None, missed_ids=missed, repairs={})
    return reports


def inputs(model, split, variant, recipe, sources):
    if split not in SPLITS:
        raise ValueError('未知分区')
    gcfg, gpath, gb = baseline.completed_model('v3', model, 'generate')
    # completed_model返回实际冻结G来源；不要求朴素V或其他修复运行完成。
    gfiles = {k: v for k, v in read_json(gpath/'checkpoint.json')['files'].items() if k != 'training_state.pt'}
    base = ROOT/f'results/v3/{model}/{split}'
    base_binding = read_json(base/'binding.json')
    if (base_binding['G'] != gb['fingerprint'] or base_binding['G_files'] != gfiles
            or base_binding['dataset'] != dataset_identity(MANIFEST)):
        raise ValueError('baseline v3原始G预测与冻结生成权重不一致')
    G, V, R = [pathwise.frozen.frozen_rows(split+'_'+k) for k in ('generate', 'verify', 'repair_seeds')]
    if (len(G), len(V), len(R)) != (60, 140, 80):
        raise ValueError('必须使用原G60+C140，其中invalid80共享修复')
    controlled = {r['sample_id']: r for r in V}
    if {r['sample_id'] for r in R} != {r['sample_id'] for r in V if not r['is_valid']}:
        raise ValueError('修复80必须恰为C140的无效子集')
    records, raw, fitted, saved, source_binding, files = main_binding(model, split)
    raw_by_id = {r['sample_id']: r for r in records}
    files += [base/'binding.json']
    originals = {}
    for row in G+R:
        sid = row['sample_id']; record = raw_by_id[sid]
        if row['task'] == 'GENERATE':
            path = base/'cases'/f'{sid}.json'; case = read_json(path); files.append(path)
            if case['row_digest'] != digest(row):
                raise ValueError('baseline G输入记录不符')
            initial = Prediction(**case['initial'])
            if actions_of(initial.text) != record['row']['candidate_plan'] or record['panel'] != 'G60':
                raise ValueError('G60必须复用同一首次生成路径')
        else:
            if (record['panel'] != 'C140' or record['row'] != controlled[sid]
                    or row['candidate_plan'] != controlled[sid]['candidate_plan']):
                raise ValueError('invalid80与C140候选或预测不一致')
            initial = Prediction(' '.join(row['candidate_plan']), 0)
        result, scoring = score_path(row, initial, 72)
        if row['task'] == 'GENERATE' and (digest(scoring) != digest(case['initial_scoring'])
                or result.success != case['initial_success']
                or case['executor_feedback'] != scoring['execution']['verification_label']):
            raise ValueError('baseline G原始接口状态、评分或反馈不一致')
        v = saved[sid]
        if record['target_text'] != scoring['execution']['verification_label']:
            raise ValueError('初始路径离线真值不一致')
        originals[sid] = dict(sample_id=sid, row_digest=digest(row), initial=asdict(initial),
            initial_scoring=scoring, initial_success=result.success,
            executor_feedback=scoring['execution']['verification_label'],
            self_verification={'prediction': deepcopy(v['prediction']),
                'effective_label': v['prediction']['text'] if v['prediction']['failure'] is None else '',
                'detail': deepcopy(v['detail'])})
    fixed = [{'executor_feedback': row['target_text'], 'self_verification':
        {'prediction': saved[row['sample_id']]['prediction'],
         'effective_label': saved[row['sample_id']]['prediction']['text'],
         'detail': saved[row['sample_id']]['detail']}} for row in V]
    source = dict(panels={name: {'verification': verification_report([originals[r['sample_id']] for r in rows])}
                         for name, rows in [('generated', G), ('controlled_repair', R)]},
        fixed_verification=verification_report(fixed),
        verification_all_candidates=verification_report(fixed+[originals[r['sample_id']] for r in G]),
        real_collision_verification=collision_report(G, originals))
    cfg = {**gcfg, 'method': METHOD}
    payload = dict(method=METHOD, model=model, split=split, variant=variant, config=recipe,
        dataset=dataset_identity(MANIFEST), G=gb['fingerprint'], G_files=gfiles,
        V=raw['source']['V'], V_files=raw['source']['V_files'],
        source_method=SOURCE, source_variant='main', source_fingerprint=source_binding['fingerprint'],
        calibration=fitted['fingerprint'], calibration_biases=fitted['calibration']['local']['biases'],
        sources=sources, input_files={str(p.relative_to(ROOT)): sha256(p) for p in files})
    from baseline.common.provenance import artifact
    return cfg,artifact(f'eval:repair:{model}:{split}:{variant}',{'fingerprint':digest(payload),**payload}),gpath,G,R,originals,source
