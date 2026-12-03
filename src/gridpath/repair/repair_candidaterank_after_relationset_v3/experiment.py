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
from . import METHOD, SOURCE, VARIANTS, FEEDBACK, STRATEGIES, K, selector_for
from ..repair_first_action_v3.policy import repair_prefix
from .selection import choose
from ..baseline_v3.data import ROOT, MANIFEST, SPLITS, load
from ..verify_set.config import evaluation_binding as source_binding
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
    expected=dict(method=METHOD,baseline='v3',verifier='improvement_verify_relation_set_v3',primary_model='t5_base',
        candidates=3,beams=3,strategies=list(STRATEGIES),
        selectors={'generated':'model_keep','controlled_repair':'model'},
        seed=42,new_training_updates=0,new_training_records=0,
        source_tokens=512,target_tokens=256,max_plan_actions=72,
        selection='fixed_by_task_no_tuning',
        acceptance='predicted_valid_and_bottleneck_score_strictly_above_original')
    if value != expected:
        raise ValueError('实验方案固定；禁止按测试更换方法或预算')
    return value


def sources():
    files = sorted(Path(__file__).parent.glob('*.py')) + [RECIPE,
        ROOT/'scripts/internal/repair_candidaterank_after_relationset_v3.py', ROOT/'scripts/run_repair_candidaterank_after_relationset_v3.sh']
    files += sorted((ROOT/'src/gridpath/repair_candidaterank_after_multitask_v3').glob('*.py'))
    from ..verify_set.config import source_files
    files += source_files()
    from ..repair_first_action_v3.experiment import sources as prefix_sources
    files += [ROOT/p for p in prefix_sources()]
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def directory(model, split):
    return RESULTS/model/split


def inputs(model,split):
    cfg,_,base,gpath,_=source_binding(SOURCE,model,split)
    root=ROOT/'results'/SOURCE/model/split
    summary=read_json(root/'summary.json')
    review_path=root.parent.parent/f'review_{split}.json'
    if (read_json(root/'binding.json')!=base or summary['fingerprint']!=base['fingerprint']
        or read_json(review_path)['status']!='passed'):
        raise ValueError('先完成同模型relation_set源评价及CPU复核')
    data=load([split+'_'+k for k in ('generate','verify','repair_seeds')])
    G,V,R=(data[split+'_'+k] for k in ('generate','verify','repair_seeds'))
    if (len(G),len(V),len(R))!=(60,140,80):raise ValueError('要求G60+C140、共享invalid80')
    cases={};files=[root/'binding.json',root/'summary.json',review_path]
    for row in G+R:
        path=root/'cases'/(row['sample_id']+'.json');case=read_json(path)
        if case['row_digest']!=digest(row):raise ValueError('源样本身份不符')
        result,scoring=score_path(row,Prediction(**case['initial']),72)
        if digest(scoring)!=digest(case['initial_scoring']) or result.success!=case['initial_success']:
            raise ValueError('源初始评分不符')
        if case['executor_feedback']!=scoring['execution']['verification_label']:
            raise ValueError('源执行器标签不符')
        sv=case['self_verification']
        if sv['effective_label']!=(sv['prediction']['text'] if sv['prediction']['failure'] is None else ''):
            raise ValueError('必须直接复用源模型预测')
        cases[row['sample_id']]=case;files.append(path)
    for row in V:
        path=root/'verification_cases'/(row['sample_id']+'.json');case=read_json(path)
        if case['row_digest']!=digest(row):raise ValueError('C140身份不符')
        if row['sample_id'] in cases and case['self_verification']!=cases[row['sample_id']]['self_verification']:
            raise ValueError('共享invalid80验证预测不一致')
        files.append(path)
    body=dict(method=METHOD,model=model,split=split,config=recipe(),dataset=sha256(MANIFEST),
        source_fingerprint=base['fingerprint'],G=base['G'],V=base['V'],sources=sources(),
        input_files={str(p.relative_to(ROOT)):sha256(p) for p in files})
    return cfg,{'fingerprint':digest(body),**body},gpath,G,R,cases,{**summary,'single_candidate_reference':summary['panels']}


def variants_for(split,model):return VARIANTS


def make_pool(row,source,feedback_source,strategy,predict,verify):
    grid=grid_from_record(row);initial=Prediction(**source['initial']);captured=[];requests=[]
    feedback=source['self_verification']['effective_label'] if feedback_source=='self' else source['executor_feedback']
    def proposal(prompt,**kwargs):
        values=predict(prompt,**kwargs)
        if len(values)!=K:raise ValueError('必须返回三个候选，禁止隐式重试')
        captured.extend(values);requests.append(dict(prompt=prompt,options=kwargs))
        return values[0]
    if strategy not in STRATEGIES:raise ValueError('未知生成策略')
    final,detail=repair_prefix(grid,initial,feedback,'grammar' if strategy=='grammar' else 'avoid',proposal,72)
    if len(requests)>1:raise ValueError('每策略最多一次三beam生成调用')
    candidates=[]
    for index,suffix in enumerate(captured):
        text=' '.join(detail['prefix']+suffix.text.lower().split())
        prediction=Prediction(text,suffix.generated_tokens,suffix.failure)
        if prediction.failure is None:
            vp,vd=verify(grid,prediction.text)
        else:vp,vd=Prediction('',0,'candidate_generation_failure'),{'probabilities':[]}
        candidates.append(dict(index=index,prediction=asdict(prediction),verification=dict(prediction=asdict(vp),
            effective_label=vp.text if vp.failure is None else '',detail=vd)))
    return dict(strategy=strategy,feedback_source=feedback_source,feedback=feedback,
        detail=detail,request=requests[0] if requests else None,candidates=candidates,fallback=asdict(final))


def build_case(row,source,predict,verify):
    outcomes={};pools={};selector=selector_for(row['task'])
    for feedback_source in FEEDBACK:
        for strategy in STRATEGIES:
            pool=make_pool(row,source,feedback_source,strategy,predict,verify)
            candidates=pool['candidates']
            index=choose(candidates,source['self_verification'],selector=='model_keep') if candidates else None
            # 完成神经选择后才离线评分；上界仅作诊断，不构成另一条修复路线。
            for candidate in candidates:
                result,scoring=score_path(row,Prediction(**candidate['prediction']),72)
                candidate.update(scoring=scoring,success=result.success,feasible=result.feasible)
            successful=[c for c in candidates if c['success']]
            pool['coverage_success']=bool(source['initial_success'] or successful)
            pred=(candidates[index]['prediction'] if index is not None else source['initial'] if candidates else pool['fallback'])
            result,scoring=score_path(row,Prediction(**pred),72)
            if not candidates:pool['coverage_success'] |= result.success
            info=dict(status='candidate_selected' if index is not None else pool['detail']['status'] if not candidates else 'original_preserved',
                model_calls=pool['detail']['model_calls'],selector=selector,strategy=strategy,selected_index=index,
                feedback=pool['feedback'],candidate_count=len(candidates),
                logical_candidate_verify_calls=sum(c['verification']['prediction']['failure']!='candidate_generation_failure' for c in candidates),
                constraint_triggered=pool['detail'].get('constraint_triggered',False))
            outcomes[feedback_source+'_'+strategy]=dict(prediction=pred,detail=info,success=result.success,feasible=result.feasible,scoring=scoring)
            pools[feedback_source+'_'+strategy]=pool
    value=dict(sample_id=row['sample_id'],row_digest=digest(row),initial=source['initial'],initial_scoring=source['initial_scoring'],
        initial_success=source['initial_success'],executor_feedback=source['executor_feedback'],self_verification=source['self_verification'],
        pools=pools,outcomes=outcomes,reference_outcomes=source['outcomes'])
    return json.loads(json.dumps(value))


def route_report(rows, cases, cfg, source, variant):
    # 复用基线全部长度、分组、最优性与修复指标；两占位项指向同一条待评路线。
    translated = [{**c, 'outcomes':{k:c['outcomes'][source+'_'+variant] for k in ('prompt','prefix')}} for c in cases]
    report = summarize_panel(rows, translated, cfg)
    result = report['repairs']['prefix']
    result['by_group'] = {kind:{key:{**group['repairs']['prefix'], 'count':group['count']}
        for key,group in groups.items()} for kind,groups in report['by_group'].items()}
    result['logical_candidate_verify_calls']=sum(c['outcomes'][source+'_'+variant]['detail'].get('logical_candidate_verify_calls',0) for c in cases)
    result['generated_candidate_slots']=sum(c['outcomes'][source+'_'+variant]['detail'].get('candidate_count',0) for c in cases)
    result['logical_verification_model_calls'] = len(rows) if source == 'self' else 0
    result['new_verification_model_calls'] = result['logical_candidate_verify_calls']
    result['selector']=selector_for(rows[0]['task']) if rows else None
    result['generator_beams']=3
    result['reused_route'] = False
    result['constraint_triggered_count'] = sum(c['outcomes'][source+'_'+variant]['detail'].get('constraint_triggered',False) for c in cases)
    result['neural_repaired_count'] = sum(not c['initial_success'] and c['outcomes'][source+'_'+variant]['success']
        and c['outcomes'][source+'_'+variant]['detail']['model_calls']==1 for c in cases)
    result['neural_suffix_success_count']=result['neural_repaired_count']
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
                pool=c['pools'][source+'_'+variant]
                if out['detail']['selected_index'] is not None:
                    suffix=out['prediction']['text'].split()[len(pool['detail']['prefix']):]
                    spatial.append(bool(suffix) and suffix[0]==actions[parsed.step-1])
    result['spatial_feedback_call_count'] = len(spatial)
    result['repeated_diagnosed_action_count'] = sum(spatial)
    result['repeated_diagnosed_action_rate'] = sum(spatial)/len(spatial) if spatial else None
    result['by_feedback_correctness'] = by_feedback
    return report['direct'], result


def report_for(model, split, cfg, binding, G, R, cases, original_summary):
    variants=variants_for(split,model)
    by_id = {c['sample_id']:c for c in cases}
    panels = {}
    for panel, rows in [('generated',G),('controlled_repair',R)]:
        selected = [by_id[r['sample_id']] for r in rows]
        body = dict(count=len(rows), feedback_routes={}, paired_comparisons={})
        for s in FEEDBACK:
            repairs = {}
            for v in variants:
                direct, repairs[v] = route_report(rows, selected, cfg, s, v)
            body['direct'] = direct
            body['feedback_routes'][s] = dict(repairs=repairs)
            body['paired_comparisons'][s] = {}
            gained=[c['sample_id'] for c in selected if c['outcomes'][s+'_hard']['success'] and not c['outcomes'][s+'_grammar']['success']]
            lost=[c['sample_id'] for c in selected if not c['outcomes'][s+'_hard']['success'] and c['outcomes'][s+'_grammar']['success']]
            body['paired_comparisons'][s]['hard_vs_grammar']=dict(gained_ids=gained,lost_ids=lost,net_success_gain=len(gained)-len(lost))
            for strategy in STRATEGIES:
                for reference in ('prompt','prefix'):
                    won=[c['sample_id'] for c in selected if c['outcomes'][s+'_'+strategy]['success'] and not c['reference_outcomes'][s+'_'+reference]['success']]
                    lost=[c['sample_id'] for c in selected if not c['outcomes'][s+'_'+strategy]['success'] and c['reference_outcomes'][s+'_'+reference]['success']]
                    body['paired_comparisons'][s][strategy+'_vs_'+reference]=dict(gained_ids=won,lost_ids=lost,net_success_gain=len(won)-len(lost))
            body.setdefault('pool_diagnostics',{})[s]={strategy:dict(
                candidate_slots=sum(len(c['pools'][s+'_'+strategy]['candidates']) for c in selected),
                unique_candidate_slots=sum(len({(x['prediction']['text'],x['prediction']['failure']) for x in c['pools'][s+'_'+strategy]['candidates']}) for c in selected),
                successful_candidate_slots=sum(x['success'] for c in selected for x in c['pools'][s+'_'+strategy]['candidates']),
                generation_pool_calls=sum(c['pools'][s+'_'+strategy]['request'] is not None for c in selected),
                coverage_success_count=sum(c['pools'][s+'_'+strategy]['coverage_success'] for c in selected),
                success_available_but_not_selected=sum(c['pools'][s+'_'+strategy]['coverage_success'] and not c['outcomes'][s+'_'+strategy]['success'] for c in selected),
                original_retained_count=sum(c['outcomes'][s+'_'+strategy]['detail']['status']=='original_preserved' for c in selected)) for strategy in STRATEGIES}
            from ..baselines.feedback import verification_report
            body['candidate_verification']=body.get('candidate_verification',{})
            body['candidate_verification'][s]={}
            for strategy in STRATEGIES:
                candidate_cases=[dict(executor_feedback=candidate['scoring']['execution']['verification_label'],self_verification=candidate['verification'])
                    for case in selected for candidate in case['pools'][s+'_'+strategy]['candidates']]
                body['candidate_verification'][s][strategy]=verification_report(candidate_cases) if candidate_cases else None
        body['verification'] = original_summary['panels'][panel]['verification']
        panels[panel] = body
    collision_diagnostics = json.loads(json.dumps(original_summary['real_collision_verification']))
    generated_cases = [by_id[r['sample_id']] for r in G]
    from ..baseline_v3.evaluation import _endpoint_goal
    for name, metrics in collision_diagnostics.items():
        selected = [c for r,c in zip(G,generated_cases) if c['initial_scoring']['execution']['error_reason']=='obstacle_collision'
            and (name!='endpoint_at_goal_collisions' or _endpoint_goal(r,c))]
        metrics['repairs'] = {s+'_'+v:sum(c['outcomes'][s+'_'+v]['success'] for c in selected) for s in FEEDBACK for v in variants}
    return dict(version='gridpath.repair_candidaterank_after_relationset_v3.v2',method=METHOD,model=model,split=split,
        fingerprint=binding['fingerprint'],panels=panels,panel_sizes=dict(generation=60,fixed_verification=140,controlled_repair_candidates=80),
        fixed_verification=original_summary['fixed_verification'],
        verification_all_candidates=original_summary['verification_all_candidates'],
        real_collision_verification=collision_diagnostics,
        verification_provenance='复用冻结relation_set v3原预测；自然碰撞修复按本分区全部路线重算',
        independent_samples=200,new_training_updates=0,new_training_records=0,
        initial_verification_reused=True,new_verify_call_policy='新增候选V实际调用见performance.actual_verify_calls',
        repair_route_slots=560,reused_route_slots=0,new_route_slots=560,
        max_generation_pool_calls=560,max_proposed_candidate_slots=1680,max_new_candidate_verify_slots=1680,
        coverage_is_offline_only=True,selectors={'generated':'model_keep','controlled_repair':'model'},
        single_candidate_reference=original_summary.get('single_candidate_reference',{}),
        variants=list(variants),
        checkpoint_policy='read_only_baseline_v3_G_and_relation_set_v3_V')


def run(model, split):
    cfg,binding,gpath,G,R,originals,source = inputs(model,split)
    dest = directory(model,split)
    if split!='dev':
        marker=RESULTS/model/'test_usage.json'
        value=dict(method=METHOD,config=recipe(),dataset=sha256(MANIFEST),sources=sources(),test_policy='固定任务选择器，两策略分别评价，无开发选型')
        if marker.exists() and read_json(marker)!=value:raise ValueError('测试协议已改变')
        write_json(marker,value)
    if (dest/'binding.json').exists() and read_json(dest/'binding.json')!=binding:raise ValueError('不能复用不同源码、输入或权重的结果')
    write_json(dest/'binding.json',binding)
    if (dest/'summary.json').exists():return review(model,split)
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from ..training_helpers import require_gpu, seed_everything
    from .predictor import RepairPredictor
    from ..verify_set.config import evaluation_binding
    from ..verify_set.model import SetStepVerifier
    from ..verify_set.runtime import network_scope
    from ..planning.verification import Verifier
    require_gpu(cfg)
    with network_scope(), GPUBudget(ROOT/'manifests/gpu_budget_total.json',cfg['gpu_hours_cap'],cfg['session_wall_seconds'],f'{METHOD}:{model}:{split}') as budget:
        seed_everything(42); torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(gpath,local_files_only=True)
        network = AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to('cuda').eval()
        predict = RepairPredictor(network,tokenizer,binding['fingerprint'],dest/'generate_cache',budget,512,256)
        _,vcfg,_,_,vpath=evaluation_binding(SOURCE,model,split)
        vt=AutoTokenizer.from_pretrained(vpath,local_files_only=True)
        vn=SetStepVerifier.from_pretrained(vpath,local_files_only=True).to('cuda').eval()
        verify=Verifier(vn,vt,vcfg,budget,dest/'verify_cache')
        cases=[]
        for row in G+R:
            p=dest/'cases'/(row['sample_id']+'.json')
            if p.exists():case=read_json(p)
            else:
                case=build_case(row,originals[row['sample_id']],predict,verify)
                write_json(p,case)
            cases.append(case)
        report=report_for(model,split,cfg,binding,G,R,cases,source)
        report['performance']=dict(seconds=time.perf_counter()-began,actual_generate_calls=predict.calls,
            generated_tokens=predict.tokens,cache_hits=predict.hits+verify.hits,actual_verify_calls=verify.calls,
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
        pools=list(saved['pools'].values());pending=[];verifications=[]
        for pool in pools:
            if pool['request']:
                suffixes=[]
                prefix=pool['detail']['prefix']
                for candidate in pool['candidates']:
                    text=' '.join(candidate['prediction']['text'].split()[len(prefix):])
                    suffixes.append(Prediction(text,candidate['prediction']['generated_tokens'],candidate['prediction']['failure']))
                    if candidate['prediction']['failure'] is None:verifications.append(candidate)
                pending.append((pool['request'],suffixes))
        def replay(prompt,**kwargs):
            req,values=pending.pop(0)
            if prompt!=req['prompt'] or kwargs!=req['options']:raise ValueError('三候选生成请求重放不一致')
            return values
        def verify(grid,text):
            value=verifications.pop(0)
            if text!=value['prediction']['text']:raise ValueError('复核候选顺序不一致')
            v=value['verification'];return Prediction(**v['prediction']),v['detail']
        rebuilt=build_case(row,originals[row['sample_id']],replay,verify)
        if pending or verifications or rebuilt!=saved:raise ValueError('候选/神经选择/离线评分重放不一致')
        for pool in saved['pools'].values():
            if pool['request']:
                for c in pool['candidates']:
                    if c['prediction']['failure'] is not None:continue
                    suffix=c['prediction']['text'].split()[len(pool['detail']['prefix']):]
                    if not suffix or any(x not in ('up','down','left','right') for x in suffix):raise ValueError('候选语法失效')
                    if len(c['prediction']['text'].split())>72:raise ValueError('候选动作超限')
                    if pool['strategy']=='hard' and pool['detail']['forbidden_first']==suffix[0]:raise ValueError('硬禁向候选违规')
        cases.append(rebuilt)
    expected=report_for(model,split,cfg,binding,G,R,cases,source)
    actual=read_json(dest/'summary.json')
    if expected!={k:v for k,v in actual.items() if k!='performance'}:raise ValueError('汇总重算不一致')
    value=dict(status='passed',method=METHOD,model=model,split=split,gpu_calls=0,checked_cases=140,checked_routes=140*2*len(variants_for(split,model)),independent_samples=200)
    write_json(dest/'review.json',value)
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
    def export(name,items):
        columns=sorted({k for row in items for k,v in row.items() if not isinstance(v,(dict,list))})
        stream=io.StringIO();writer=csv.DictWriter(stream,columns,extrasaction='ignore');writer.writeheader()
        for row in items:writer.writerow({k:v for k,v in row.items() if k in columns})
        (RESULTS/f'{name}_{split}.csv').write_text(stream.getvalue())
    by_error=[];candidate_verification=[];pool_rows=[]
    for model,report in reports.items():
        for panel,body in report['panels'].items():
            for feedback,route in body['feedback_routes'].items():
                for strategy,metrics in route['repairs'].items():
                    for reason,values in metrics['by_group']['original_error'].items():
                        by_error.append(dict(model=model,panel=panel,feedback=feedback,strategy=strategy,selector=metrics['selector'],error=reason,**values))
                    diagnostics=body['pool_diagnostics'][feedback][strategy]
                    pool_rows.append(dict(model=model,panel=panel,feedback=feedback,strategy=strategy,selector=metrics['selector'],**diagnostics))
            for feedback,strategies in body['candidate_verification'].items():
                for strategy,values in strategies.items():
                    if values is not None:
                        for verifier,metrics in values.items():
                            candidate_verification.append(dict(model=model,panel=panel,feedback=feedback,strategy=strategy,verifier=verifier,**metrics))
    export('by_error',by_error)
    export('candidate_verification',candidate_verification)
    export('pool_diagnostics',pool_rows)
    return dict(method=METHOD,split=split,models=list(reports),complete=True)


def main():
    parser=argparse.ArgumentParser(description='三候选模型复核与保留原路径；无需训练')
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
                from ..repair_first_action_v3.constraints import ActionGrammar
                tokenizer=AutoTokenizer.from_pretrained(gpath,local_files_only=True)
                for banned in (None,'up','down','left','right'):
                    ActionGrammar(tokenizer,72,banned)
                # 原单候选输出不是本方法的生成缓存；只检查源概率和本轮前缀可构造。
                for row in G+R:
                    c=originals[row['sample_id']]
                    for feedback_source in FEEDBACK:
                        label=c['self_verification']['effective_label'] if feedback_source=='self' else c['executor_feedback']
                        repair_prefix(grid_from_record(row),Prediction(**c['initial']),label,'grammar',
                            lambda *a,**k:Prediction('up',1),72)
                    if not c['self_verification']['prediction']['failure']:
                        from .selection import valid_score
                        if valid_score(c['self_verification']) is None:raise ValueError('源V缺少神经概率')
                value=dict(status='ready',method=METHOD,model=model,split=split,fingerprint=binding['fingerprint'],G=len(G),C=140,R=len(R),gpu_calls=0)
                write_json(RESULTS/model/f'preflight_{split}.json',value)
            elif args.command in ('evaluate','test'):value=run(model,split)
            elif args.command=='review':value=review(model,split)
            else:continue
            print(value,flush=True)
        if args.command!='prepare':print(summarize(args.models,split),flush=True)
