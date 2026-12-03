"""冻结G/V候选与反馈，单次修复消融；开发/单错/双错共用G60+C140。"""
import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import csv
import io
import json
import time
import yaml
from . import METHOD, SOURCE, VARIANTS, FEEDBACK
from .policy import repair_prefix
from ..baseline_v3.data import ROOT, MANIFEST, SPLITS, load
from ..verify_multitask_calibrated.config import evaluation_binding as source_binding
from ..training_config import read_json, write_json, sha256, digest, model_keys
from ..data_schema import grid_from_record
from ..inference import Prediction, score_path
from ..evaluation import summarize_panel
from ..metrics import parse_verification_label
from ..resources import GPUBudget

RESULTS = ROOT / 'results' / METHOD
RECIPE = ROOT / 'configs' / (METHOD + '.yaml')


def recipe():
    value = yaml.safe_load(RECIPE.read_text())
    expected = dict(method=METHOD, baseline='v3', verifier='improvement_verify_multitask_v3',
        primary_model='t5_base', variants=list(VARIANTS), feedback_sources=list(FEEDBACK), seed=42,
        max_repair_calls_per_route=1, new_training_records=0, new_training_updates=0,
        max_plan_actions=72, source_tokens=512, target_tokens=256)
    if value != expected:
        raise ValueError('实验方案固定；禁止按测试更换方法或预算')
    return value


def sources():
    files = sorted(Path(__file__).parent.glob('*.py')) + [RECIPE,
        ROOT/'scripts/internal/repair_first_action_v3.py', ROOT/'scripts/run_repair_first_action_v3.sh']
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def directory(model, split):
    return RESULTS/model/split


def inputs(model, split):
    cfg, _, binding, gpath, _ = source_binding(SOURCE, model, split)
    root = ROOT/'results'/SOURCE/model/split
    if read_json(root/'binding.json') != binding:
        raise ValueError('源评价身份与当前G/V或校准不一致')
    summary = read_json(root/'summary.json')
    if summary['fingerprint'] != binding['fingerprint']:
        raise ValueError('源汇总身份不符')
    if read_json(root.parent.parent/f'review_{split}.json')['status'] != 'passed':
        raise ValueError('需要已完成CPU复核的multitask主线源评价')
    data = load([split+'_'+k for k in ('generate', 'verify', 'repair_seeds')])
    G, V, R = (data[split+'_'+k] for k in ('generate', 'verify', 'repair_seeds'))
    if (len(G), len(V), len(R)) != (60, 140, 80):
        raise ValueError('要求G60+C140，其中invalid80共享修复')
    files = [root/'binding.json', root/'summary.json', root.parent.parent/f'review_{split}.json']
    originals = {}
    for row in G+R:
        p = root/'cases'/(row['sample_id']+'.json')
        c = read_json(p)
        if c['row_digest'] != digest(row):
            raise ValueError('源候选与v3样本不一致')
        original, scoring = score_path(row, Prediction(**c['initial']), 72)
        if digest(scoring) != digest(c['initial_scoring']) or original.success != c['initial_success']:
            raise ValueError('源初始路径评分不一致')
        if c['executor_feedback'] != scoring['execution']['verification_label']:
            raise ValueError('源执行器反馈不一致')
        sv = c['self_verification']
        if sv['effective_label'] != (sv['prediction']['text'] if sv['prediction']['failure'] is None else ''):
            raise ValueError('模型反馈必须直接复用原预测，不补全标签')
        originals[row['sample_id']] = c
        files.append(p)
    for row in V:
        p = root/'verification_cases'/(row['sample_id']+'.json')
        c = read_json(p)
        if c['row_digest'] != digest(row):
            raise ValueError('C140源验证样本不一致')
        if row['sample_id'] in originals and c['self_verification'] != originals[row['sample_id']]['self_verification']:
            raise ValueError('共享invalid80必须使用相同验证预测')
        files.append(p)
    body = dict(method=METHOD, model=model, split=split, config=recipe(), dataset=sha256(MANIFEST),
        source_method=SOURCE, source_fingerprint=binding['fingerprint'], G=binding['G'], V=binding['V'],
        sources=sources(), input_files={str(p.relative_to(ROOT)):sha256(p) for p in files})
    return cfg, {'fingerprint':digest(body), **body}, gpath, G, R, originals, summary


def build_case(row, source, predict):
    grid = grid_from_record(row)
    initial = Prediction(**source['initial'])
    outcomes = {key:source['outcomes'][key] for key in
        (s+'_'+v for s in FEEDBACK for v in ('prompt', 'prefix'))}
    for s in FEEDBACK:
        feedback = source['self_verification']['effective_label'] if s == 'self' else source['executor_feedback']
        for v in ('grammar', 'avoid'):
            final, detail = repair_prefix(grid, initial, feedback, v, predict, max_actions=72)
            result, scoring = score_path(row, final, 72)
            outcomes[s+'_'+v] = dict(prediction=asdict(final), detail=detail, scoring=scoring,
                success=result.success, feasible=result.feasible)
    result = dict(sample_id=row['sample_id'], row_digest=digest(row), initial=source['initial'],
        initial_scoring=source['initial_scoring'], initial_success=source['initial_success'],
        executor_feedback=source['executor_feedback'], self_verification=source['self_verification'],
        outcomes=outcomes)
    return json.loads(json.dumps(result))


def route_report(rows, cases, cfg, source, variant):
    # 复用基线全部长度、分组、最优性与修复指标；两占位项指向同一条待评路线。
    translated = [{**c, 'outcomes':{k:c['outcomes'][source+'_'+variant] for k in ('prompt','prefix')}} for c in cases]
    report = summarize_panel(rows, translated, cfg)
    result = report['repairs']['prefix']
    result['by_group'] = {kind:{key:{**group['repairs']['prefix'], 'count':group['count']}
        for key,group in groups.items()} for kind,groups in report['by_group'].items()}
    result['logical_verification_model_calls'] = len(rows) if source == 'self' else 0
    result['new_verification_model_calls'] = 0
    result['reused_route'] = variant in ('prompt','prefix')
    result['constraint_triggered_count'] = sum(c['outcomes'][source+'_'+variant]['detail'].get('constraint_triggered',False) for c in cases)
    result['neural_repaired_count'] = sum(not c['initial_success'] and c['outcomes'][source+'_'+variant]['success']
        and c['outcomes'][source+'_'+variant]['detail']['model_calls']==1 for c in cases)
    result['residual_error_transitions'] = dict(Counter(
        (c['initial_scoring']['execution']['error_reason'] or 'valid')+'->'+
        ('valid' if c['outcomes'][source+'_'+variant]['success'] else
         c['outcomes'][source+'_'+variant]['scoring']['interface_failure'] or
         c['outcomes'][source+'_'+variant]['scoring']['execution']['error_reason'] or 'unsuccessful') for c in cases))
    spatial = []
    by_feedback = {}
    for c in cases:
        label = c['self_verification']['effective_label'] if source=='self' else c['executor_feedback']
        parsed = parse_verification_label(label)
        out = c['outcomes'][source+'_'+variant]
        correct = label == c['executor_feedback']
        group = by_feedback.setdefault('correct' if correct else 'incorrect',dict(count=0,repaired=0,valid_destroyed=0))
        group['count'] += 1
        group['repaired'] += not c['initial_success'] and out['success']
        group['valid_destroyed'] += c['initial_success'] and not out['success']
        if parsed and not parsed.valid and parsed.reason.value in ('obstacle_collision','out_of_bounds'):
            actions = c['initial']['text'].split()
            if out['detail']['model_calls']==1 and 1<=parsed.step<=len(actions):
                suffix = out['detail'].get('suffix',{}).get('text','').split()
                # 提示修复输出完整路径，不把其第一步当后缀动作。
                if variant!='prompt':spatial.append(bool(suffix) and suffix[0]==actions[parsed.step-1])
    result['spatial_feedback_call_count'] = len(spatial)
    result['repeated_diagnosed_action_count'] = sum(spatial)
    result['repeated_diagnosed_action_rate'] = sum(spatial)/len(spatial) if spatial else None
    result['by_feedback_correctness'] = by_feedback
    return report['direct'], result


def report_for(model, split, cfg, binding, G, R, cases, original_summary):
    by_id = {c['sample_id']:c for c in cases}
    panels = {}
    for panel, rows in [('generated',G),('controlled_repair',R)]:
        selected = [by_id[r['sample_id']] for r in rows]
        body = dict(count=len(rows), feedback_routes={}, paired_comparisons={})
        for s in FEEDBACK:
            repairs = {}
            for v in VARIANTS:
                direct, repairs[v] = route_report(rows, selected, cfg, s, v)
            body['direct'] = direct
            body['feedback_routes'][s] = dict(repairs=repairs)
            body['paired_comparisons'][s] = {}
            for control in ('prefix','grammar'):
                gained = [c['sample_id'] for c in selected if c['outcomes'][s+'_avoid']['success'] and not c['outcomes'][s+'_'+control]['success']]
                lost = [c['sample_id'] for c in selected if not c['outcomes'][s+'_avoid']['success'] and c['outcomes'][s+'_'+control]['success']]
                body['paired_comparisons'][s]['avoid_vs_'+control] = dict(gained_ids=gained,lost_ids=lost,net_success_gain=len(gained)-len(lost))
        body['verification'] = original_summary['panels'][panel]['verification']
        panels[panel] = body
    collision_diagnostics = json.loads(json.dumps(original_summary['real_collision_verification']))
    generated_cases = [by_id[r['sample_id']] for r in G]
    from ..baseline_v3.evaluation import _endpoint_goal
    for name, metrics in collision_diagnostics.items():
        selected = [c for r,c in zip(G,generated_cases) if c['initial_scoring']['execution']['error_reason']=='obstacle_collision'
            and (name!='endpoint_at_goal_collisions' or _endpoint_goal(r,c))]
        metrics['repairs'] = {s+'_'+v:sum(c['outcomes'][s+'_'+v]['success'] for c in selected) for s in FEEDBACK for v in VARIANTS}
    return dict(version='gridpath.repair_first_action_v3.v1',method=METHOD,model=model,split=split,
        fingerprint=binding['fingerprint'],panels=panels,panel_sizes=dict(generation=60,fixed_verification=140,controlled_repair_candidates=80),
        fixed_verification=original_summary['fixed_verification'],
        verification_all_candidates=original_summary['verification_all_candidates'],
        real_collision_verification=collision_diagnostics,
        verification_provenance='复用冻结multitask v3原预测；自然碰撞修复计数重算为八路线',
        independent_samples=200,new_training_updates=0,new_training_records=0,new_verify_calls=0,
        repair_route_slots=1120,reused_route_slots=560,new_route_slots=560,
        checkpoint_policy='read_only_baseline_v3_G_and_multitask_v3_V')


def freeze(model):
    dev = directory(model,'dev')
    summary = read_json(dev/'summary.json')
    if read_json(dev/'review.json')['status']!='passed':raise ValueError('先完成开发评价和CPU复核')
    return dict(method=METHOD,model=model,dev_binding=summary['fingerprint'],dev_summary=sha256(dev/'summary.json'),
        config=recipe(),sources=sources(),selection='全部消融报告，无性能门槛，不按测试调整')


def run(model, split):
    cfg,binding,gpath,G,R,originals,source = inputs(model,split)
    dest = directory(model,split)
    if split!='dev':
        lock = freeze(model)
        if read_json(RESULTS/model/'development_lock.json')!=lock:raise ValueError('开发协议已改变')
        marker = RESULTS/model/'test_usage.json'
        value = dict(development_lock=lock,dataset=sha256(MANIFEST),test_policy='历史已使用测试，非新盲测')
        if marker.exists() and read_json(marker)!=value:raise ValueError('测试开始后协议不得改变')
        write_json(marker,value)
    if (dest/'binding.json').exists() and read_json(dest/'binding.json')!=binding:raise ValueError('不能复用不同源码、输入或权重的结果')
    write_json(dest/'binding.json',binding)
    if (dest/'summary.json').exists():return review(model,split)
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from ..training_helpers import require_gpu, seed_everything
    from .predictor import RepairPredictor
    require_gpu(cfg)
    with GPUBudget(ROOT/'manifests/gpu_budget_total.json',cfg['gpu_hours_cap'],cfg['session_wall_seconds'],f'{METHOD}:{model}:{split}') as budget:
        seed_everything(42); torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(gpath,local_files_only=True)
        network = AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to('cuda').eval()
        predict = RepairPredictor(network,tokenizer,binding['fingerprint'],dest/'generate_cache',budget,512,256)
        cases=[]
        for row in G+R:
            p=dest/'cases'/(row['sample_id']+'.json')
            if p.exists():case=read_json(p)
            else:
                case=build_case(row,originals[row['sample_id']],predict)
                write_json(p,case)
            cases.append(case)
        report=report_for(model,split,cfg,binding,G,R,cases,source)
        report['performance']=dict(seconds=time.perf_counter()-began,actual_generate_calls=predict.calls,
            generated_tokens=predict.tokens,cache_hits=predict.hits,actual_verify_calls=0,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),scope='当前执行会话，累计成本见共享账本')
        write_json(dest/'summary.json',report)
    return review(model,split)


def review(model,split):
    cfg,binding,_,G,R,originals,source=inputs(model,split)
    dest=directory(model,split)
    if read_json(dest/'binding.json')!=binding:raise ValueError('重放身份不一致')
    cases=[]
    for row in G+R:
        saved=read_json(dest/'cases'/(row['sample_id']+'.json'))
        pending=[]
        for s in FEEDBACK:
            for v in ('grammar','avoid'):
                detail=saved['outcomes'][s+'_'+v]['detail']
                if detail['model_calls']:
                    suffix=Prediction(**detail['suffix'])
                    actions=suffix.text.split()
                    if suffix.failure is None:
                        if not actions or any(a not in ('up','down','left','right') for a in actions):raise ValueError('动作语法约束失效')
                        if len(actions)>detail['remaining_actions']:raise ValueError('动作数量约束失效')
                        if detail['forbidden_first'] and actions[0]==detail['forbidden_first']:raise ValueError('首步禁向失效')
                    pending.append((detail,suffix))
        def replay(prompt,**kwargs):
            detail,suffix=pending.pop(0)
            expected=dict(constrained=detail['constrained'],forbidden_first=detail['forbidden_first'],max_actions=detail['remaining_actions'])
            if prompt!=detail['prompt'] or kwargs!=expected:raise ValueError('重放输入/约束不一致')
            return suffix
        rebuilt=build_case(row,originals[row['sample_id']],replay)
        if pending or rebuilt!=saved:raise ValueError('逐例策略或评分重放失败')
        cases.append(rebuilt)
    expected=report_for(model,split,cfg,binding,G,R,cases,source)
    actual=read_json(dest/'summary.json')
    if expected!={k:v for k,v in actual.items() if k!='performance'}:raise ValueError('汇总重算不一致')
    value=dict(status='passed',method=METHOD,model=model,split=split,gpu_calls=0,checked_cases=140,checked_routes=1120,independent_samples=200)
    write_json(dest/'review.json',value)
    if split=='dev':write_json(RESULTS/model/'development_lock.json',freeze(model))
    return value


def summarize(models,split):
    reports={m:read_json(directory(m,split)/'summary.json') for m in models}
    value=dict(method=METHOD,split=split,models=reports,complete=True)
    write_json(RESULTS/f'summary_{split}.json',value)
    rows=[]
    for model,report in reports.items():
        for panel,body in report['panels'].items():
            rows.append(dict(model=model,panel=panel,verifier='offline_scoring',method='direct',**body['direct']))
            for s,route in body['feedback_routes'].items():
                for v,metrics in route['repairs'].items():rows.append(dict(model=model,panel=panel,verifier=s,method=v,**metrics))
    fields=['model','panel','verifier','method']+sorted({k for r in rows for k,v in r.items() if k not in ('model','panel','verifier','method') and not isinstance(v,(dict,list))})
    stream=io.StringIO();writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader()
    for row in rows:writer.writerow({k:v for k,v in row.items() if k in fields})
    (RESULTS/f'metrics_{split}.csv').write_text(stream.getvalue())
    verification=[]
    for model,report in reports.items():
        for panel,body in [('fixed_C140',report['fixed_verification']),
            ('generated_G60',report['panels']['generated']['verification']),
            ('controlled_C_invalid80',report['panels']['controlled_repair']['verification'])]:
            for verifier,metrics in body.items():
                verification.append(dict(model=model,panel=panel,verifier=verifier,**metrics))
    fields=['model','panel','verifier']+sorted({k for r in verification for k,v in r.items()
        if k not in ('model','panel','verifier') and not isinstance(v,(dict,list))})
    stream=io.StringIO();writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader()
    for row in verification:writer.writerow({k:v for k,v in row.items() if k in fields})
    (RESULTS/f'verification_{split}.csv').write_text(stream.getvalue())
    return dict(method=METHOD,split=split,models=list(reports),complete=True)


def main():
    parser=argparse.ArgumentParser(description='首错反馈引导首步禁向修复；无需训练')
    parser.add_argument('command',choices=['prepare','evaluate','test','review','summarize'])
    parser.add_argument('--models',nargs='+',choices=model_keys(),default=['t5_base'])
    parser.add_argument('--split',choices=SPLITS,default='dev')
    args=parser.parse_args()
    splits=SPLITS if args.command=='prepare' else ('test_id','test_ood') if args.command=='test' else (args.split,)
    for split in splits:
        for model in args.models:
            if args.command=='prepare':
                _,binding,gpath,G,R,originals,_=inputs(model,split)
                from transformers import AutoTokenizer
                from .constraints import ActionGrammar
                tokenizer=AutoTokenizer.from_pretrained(gpath,local_files_only=True)
                for banned in (None,'up','down','left','right'):
                    ActionGrammar(tokenizer,72,banned)
                # 对全部现有候选检查前缀策略输入/输出一致，不调用模型。
                for row in G+R:
                    c=originals[row['sample_id']]
                    for feedback_source in FEEDBACK:
                        old=c['outcomes'][feedback_source+'_prefix']
                        def replay_prefix(prompt,**kwargs):
                            if prompt!=old['detail']['prompt']:raise ValueError('前缀子问题与现有对照不一致')
                            return Prediction(**old['detail']['suffix'])
                        label=c['self_verification']['effective_label'] if feedback_source=='self' else c['executor_feedback']
                        rebuilt,_=repair_prefix(grid_from_record(row),Prediction(**c['initial']),label,'prefix',replay_prefix,72)
                        if asdict(rebuilt)!=old['prediction']:raise ValueError('前缀对照与迁移策略输出不一致')
                value=dict(status='ready',method=METHOD,model=model,split=split,fingerprint=binding['fingerprint'],G=len(G),C=140,R=len(R),gpu_calls=0)
                write_json(RESULTS/model/f'preflight_{split}.json',value)
            elif args.command in ('evaluate','test'):value=run(model,split)
            elif args.command=='review':value=review(model,split)
            else:continue
            print(value,flush=True)
        if args.command!='prepare':print(summarize(args.models,split),flush=True)
