"""新建方法独立读写；既有来源只读，正式CUDA任务由用户启动。"""
import argparse
import csv
import io
import json
import time
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import yaml
from . import METHOD, SOURCE, VARIANTS, STRATEGIES, FEEDBACK
from .policy import run_route
from ..repair_candidaterank_after_multitask_v3 import selector_for
from ..baseline_v3.data import ROOT, MANIFEST, SPLITS
from ..training_config import read_json, write_json, sha256, digest, model_keys
from ..data_schema import grid_from_record
from ..inference import Prediction, score_path
from ..evaluation import summarize_panel
from ..baselines.feedback import verification_report

RESULTS = ROOT/'results'/METHOD
RECIPE = ROOT/'configs'/(METHOD+'.yaml')


def recipe():
    value=yaml.safe_load(RECIPE.read_text())
    expected=dict(method=METHOD, baseline='v3', verifier='improvement_verify_multitask_pathwise_v3',
                  primary_model='t5_base', variants={k:dict(rounds=r,candidates=n) for k,(r,n) in VARIANTS.items()},
                  strategies=list(STRATEGIES), feedback=list(FEEDBACK),
                  selectors=dict(generated='model_keep',controlled_repair='model'),
                  working_selector='latest_new_candidates_model',max_candidates_per_route=6,
                  max_plan_actions=72,source_tokens=512,target_tokens=256,seed=42,
                  new_training_records=0,new_training_updates=0)
    if value!=expected:raise ValueError('固定方案不可按测试修改')
    return value


def sources():
    from ..pathwise_study_v3.config import sources as verifier_sources
    files = list(Path(__file__).parent.glob('*.py')) + [RECIPE,
        ROOT/'scripts/repair_iterative_after_multitask_pathwise_v3.py',
        ROOT/'scripts/run_repair_iterative_after_multitask_pathwise_v3.sh',
        ROOT/'scripts/analyze_repair_iterative_after_multitask_pathwise_v3.py']
    # 直接复用的生成/策略/选择器及其依赖；不读取另一方法的权重或结果。
    for package in ('repair_first_action_v3', 'repair_candidaterank_after_multitask_v3'):
        names = ('__init__', 'policy', 'constraints') if package.startswith('repair_first') else ('__init__', 'selection')
        files += [ROOT/f'src/gridpath/{package}/{name}.py' for name in names]
    files += [ROOT/path for path in verifier_sources()]
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(set(files))}


def directory(model,split,variant):return RESULTS/model/split/variant


def inputs(model, split, variant):
    if variant not in VARIANTS:
        raise ValueError('未知配置')
    from .source import inputs as source_inputs
    return source_inputs(model, split, variant, recipe(), sources())


def build_case(row,source,variant,predict,verify):
    grid=grid_from_record(row);routes={};outcomes={}
    for feedback in FEEDBACK:
        for strategy in STRATEGIES:
            def executor(pred):return score_path(row,pred,72)[1]['execution']['verification_label']
            route=run_route(grid,source['initial'],source['self_verification'],source['executor_feedback'],
                            selector_for(row['task']),strategy,feedback,variant,predict,verify,executor)
            # 整条路线完成后才将真值字段加入存档，选择器永远不接触评分。
            for candidate in route['candidates']:
                result,scoring=score_path(row,Prediction(**candidate['prediction']),72)
                candidate.update(success=result.success,feasible=result.feasible,scoring=scoring)
            for rnd in route['rounds']:
                result,_=score_path(row,Prediction(**rnd['final_prediction']),72)
                rnd['final_success']=result.success
                rnd['input_truth_feedback']=score_path(row,Prediction(**rnd['input_prediction']),72)[1]['execution']['verification_label']
                rnd['feedback_correct']=rnd['feedback']==rnd['input_truth_feedback']
            result,scoring=score_path(row,Prediction(**route['prediction']),72)
            route.update(success=result.success,feasible=result.feasible,scoring=scoring)
            key=feedback+'_'+strategy
            routes[key]=route
            outcomes[key]=dict(prediction=route['prediction'],detail=route['detail'],
                               success=result.success,feasible=result.feasible,scoring=scoring)
    return json.loads(json.dumps(dict(sample_id=row['sample_id'],row_digest=digest(row),variant=variant,
        initial=source['initial'],initial_scoring=source['initial_scoring'],initial_success=source['initial_success'],
        self_verification=source['self_verification'],executor_feedback=source['executor_feedback'],
        routes=routes,outcomes=outcomes)))


def paired(cases,a,b):
    gain=[c['sample_id'] for c in cases if a(c) and not b(c)]
    lost=[c['sample_id'] for c in cases if b(c) and not a(c)]
    return dict(gained_ids=gain,lost_ids=lost,net_success_gain=len(gain)-len(lost))


def route_metrics(rows,cases,cfg,route_key,variant):
    translated=[{**c,'outcomes':{k:c['outcomes'][route_key] for k in ('prompt','prefix')}} for c in cases]
    report=summarize_panel(rows,translated,cfg);metrics=report['repairs']['prefix']
    metrics['by_group']={kind:{key:{**x['repairs']['prefix'],'count':x['count']} for key,x in groups.items()}
                         for kind,groups in report['by_group'].items()}
    routes=[c['routes'][route_key] for c in cases]
    metrics.update(selector=selector_for(rows[0]['task']),variant=variant,
        max_rounds=VARIANTS[variant][0],candidates_per_pool=VARIANTS[variant][1],
        logical_candidate_verify_calls=sum(r['detail']['logical_candidate_verify_calls'] for r in routes),
        generated_candidate_slots=sum(c['origin']=='neural' for r in routes for c in r['candidates']),
        total_candidate_slots=sum(len(r['candidates']) for r in routes),
        stop_reasons=dict(Counter(r['stop_reason'] for r in routes)),
        selected_rounds=dict(Counter(str(r['detail']['selected_round']) for r in routes)),
        neural_suffix_success_count=sum(not c['initial_success'] and c['outcomes'][route_key]['success']
            and c['outcomes'][route_key]['detail']['status']=='prefix_regeneration' for c in cases),
        empty_suffix_repair_count=sum(not c['initial_success'] and c['outcomes'][route_key]['success']
            and c['outcomes'][route_key]['detail']['status']=='empty_suffix_at_goal' for c in cases),
        residual_error_transitions=dict(Counter((c['initial_scoring']['execution']['error_reason'] or c['initial_scoring'].get('interface_failure') or ('valid' if c['initial_success'] else 'unsuccessful'))+'->'+
            ('valid' if c['outcomes'][route_key]['success'] else c['outcomes'][route_key]['scoring']['execution']['error_reason'] or 'interface_failure') for c in cases)))
    round_reports={}
    feedback_groups={}
    for case in cases:
        route=case['routes'][route_key]
        for rnd in route['rounds']:
            name='correct' if rnd['feedback_correct'] else 'incorrect'
            group=feedback_groups.setdefault(name,dict(rounds=0,final_success_after_round=0,original_invalid_rounds=0,repaired_original_failures=0,valid_destroyed_after_round=0))
            group['rounds']+=1;group['final_success_after_round']+=rnd['final_success']
            group['original_invalid_rounds']+=not case['initial_success']
            group['repaired_original_failures']+=not case['initial_success'] and rnd['final_success']
            group['valid_destroyed_after_round']+=case['initial_success'] and not rnd['final_success']
    metrics['feedback_correctness_by_round']=feedback_groups
    metrics['feedback_changed_between_executed_rounds']=sum(a['feedback']!=b['feedback'] for route in routes for a,b in zip(route['rounds'],route['rounds'][1:]))
    for number in range(1,VARIANTS[variant][0]+1):
        available=[[v for v in c['routes'][route_key]['candidates'] if v['round']<=number] for c in cases]
        final=[next((r['final_success'] for r in reversed(c['routes'][route_key]['rounds']) if r['number']<=number),c['initial_success']) for c in cases]
        before=[next((r['final_success'] for r in reversed(c['routes'][route_key]['rounds']) if r['number']<number),c['initial_success']) for c in cases]
        coverage=[c['initial_success'] or any(x['success'] for x in pool) for c,pool in zip(cases,available)]
        previous_coverage=[c['initial_success'] or any(v['success'] for v in c['routes'][route_key]['candidates'] if v['round']<number) for c in cases]
        round_candidates=[v for r in routes for v in r['candidates'] if v['round']==number]
        round_verification=verification_report([dict(executor_feedback=v['scoring']['execution']['verification_label'],self_verification=v['verification']) for v in round_candidates]) if round_candidates else None
        round_reports[str(number)]=dict(count=len(rows),new_coverage_count=sum(cv and not prev for cv,prev in zip(coverage,previous_coverage)),
            candidate_verification=round_verification,
            gained_ids=[c['sample_id'] for c,a,b in zip(cases,before,final) if b and not a],
            lost_ids=[c['sample_id'] for c,a,b in zip(cases,before,final) if a and not b],executed_rounds=sum(any(r['number']==number for r in x['rounds']) for x in routes),
            cumulative_success_count=sum(final),cumulative_coverage_count=sum(coverage),
            success_available_but_not_selected=sum(cv and not s for cv,s in zip(coverage,final)),
            gained_count=sum(b and not a for a,b in zip(before,final)),lost_count=sum(a and not b for a,b in zip(before,final)),
            repaired_original_failures=sum(s and not c['initial_success'] for c,s in zip(cases,final)),
            destroyed_original_valid=sum(c['initial_success'] and not s for c,s in zip(cases,final)))
    metrics['rounds']=round_reports
    all_candidates=[v for r in routes for v in r['candidates']]
    pool=dict(candidate_slots=len(all_candidates),
        unique_candidate_slots=sum(len({v['prediction']['text'] for v in r['candidates']}) for r in routes),
        successful_candidate_slots=sum(v['success'] for v in all_candidates),
        coverage_success_count=sum(c['initial_success'] or any(v['success'] for v in c['routes'][route_key]['candidates']) for c in cases),
        generation_pool_calls=metrics['logical_repair_model_calls'],
        duplicate_candidate_slots=sum(len(r['candidates'])-len({v['prediction']['text'] for v in r['candidates']}) for r in routes))
    pool['success_available_but_not_selected']=pool['coverage_success_count']-metrics['success_count']
    candidate_v=verification_report([dict(executor_feedback=v['scoring']['execution']['verification_label'],self_verification=v['verification'])
                                     for v in all_candidates]) if all_candidates else None
    return report['direct'],metrics,pool,candidate_v


def report_for(model,split,variant,cfg,binding,G,R,cases,source):
    by_id={c['sample_id']:c for c in cases};panels={}
    for panel,rows in [('generated',G),('controlled_repair',R)]:
        chosen=[by_id[r['sample_id']] for r in rows];body=dict(count=len(rows),feedback_routes={},pool_diagnostics={},candidate_verification={},paired_comparisons={})
        for feedback in FEEDBACK:
            repairs={};body['pool_diagnostics'][feedback]={};body['candidate_verification'][feedback]={};body['paired_comparisons'][feedback]={}
            for strategy in STRATEGIES:
                key=feedback+'_'+strategy
                direct,r,p,v=route_metrics(rows,chosen,cfg,key,variant)
                repairs[strategy]=r;body['direct']=direct
                body['pool_diagnostics'][feedback][strategy]=p;body['candidate_verification'][feedback][strategy]=v
            body['feedback_routes'][feedback]=dict(repairs=repairs)
            body['paired_comparisons'][feedback]['hard_vs_grammar']=paired(chosen,
                lambda c:c['outcomes'][feedback+'_hard']['success'],lambda c:c['outcomes'][feedback+'_grammar']['success'])
        body['verification']=source['panels'][panel]['verification'];panels[panel]=body
    collision=json.loads(json.dumps(source['real_collision_verification']))
    from ..baseline_v3.evaluation import _endpoint_goal
    for name,metrics in collision.items():
        selected=[by_id[r['sample_id']] for r in G if by_id[r['sample_id']]['initial_scoring']['execution']['error_reason']=='obstacle_collision'
                  and (name!='endpoint_at_goal_collisions' or _endpoint_goal(r,by_id[r['sample_id']]))]
        metrics['repairs']={f+'_'+s:sum(c['outcomes'][f+'_'+s]['success'] for c in selected) for f in FEEDBACK for s in STRATEGIES}
    return dict(version='gridpath.repair_iterative.v3',method=METHOD,model=model,split=split,variant=variant,
        fingerprint=binding['fingerprint'],panels=panels,fixed_verification=source['fixed_verification'],
        verification_all_candidates=source['verification_all_candidates'],real_collision_verification=collision,
        independent_samples=200,new_training_records=0,new_training_updates=0,initial_verification_reused=True,
        repair_route_slots=560,max_generation_pool_calls=560*VARIANTS[variant][0],
        max_proposed_candidate_slots=560*VARIANTS[variant][0]*VARIANTS[variant][1],
        max_candidate_verify_slots=560*VARIANTS[variant][0]*VARIANTS[variant][1],
        executor_feedback_policy='executor每轮反馈，候选排序始终是冻结神经V；self每轮仅模型反馈',
        checkpoint_policy='frozen_baseline_v3_G_and_pathwise_main_tracker_calibrated',coverage_is_offline_only=True)


def run(model,split,variant,device='cuda:0',min_free_gib=4.):
    cfg,binding,gpath,G,R,originals,source=inputs(model,split,variant)
    dest=directory(model,split,variant)
    if (dest/'binding.json').exists() and read_json(dest/'binding.json')!=binding:
        raise ValueError('源码/数据/权重变化，不能混用缓存')
    if (dest/'summary.json').exists():return review(model,split,variant)
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from ..training_helpers import require_gpu,seed_everything
    from ..resources import GPUBudget
    from .predictor import RepairPredictor
    from ..pathwise_study_v3 import config as vsource
    from ..verify_multitask_tracker.model import TrackerVerifier
    from .verifier import Verifier
    if torch.device(device).type!='cuda':raise ValueError('正式评价只接受指定CUDA设备')
    torch.cuda.set_device(device);require_gpu(cfg)
    import gc
    gc.collect();torch.cuda.empty_cache()  # 只释放本进程上一配置的空闲缓存，不干预其他任务。
    free,total=torch.cuda.mem_get_info()
    if free<min_free_gib*1024**3:
        raise RuntimeError(f'当前空闲显存仅{free/1024**3:.2f}GiB，低于资源预检{min_free_gib:.2f}GiB；未加载模型。请换运行时机或明确调整--min-free-gib。')
    write_json(dest/'binding.json',binding)
    if split!='dev':
        marker=RESULTS/model/f'test_usage_{variant}.json'
        value=dict(method=METHOD,variant=variant,config=recipe(),sources=sources(),dataset=sha256(MANIFEST))
        if marker.exists() and read_json(marker)!=value:raise ValueError('测试固定身份已改变')
        write_json(marker,value)
    with GPUBudget(ROOT/'manifests/gpu_budget_total.json',cfg['gpu_hours_cap'],cfg['session_wall_seconds'],f'{METHOD}:{model}:{split}:{variant}') as budget:
        seed_everything(42);torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        tokenizer=AutoTokenizer.from_pretrained(gpath,local_files_only=True)
        network=AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to(device).eval()
        predict=RepairPredictor(network,tokenizer,binding['fingerprint'],dest/'generate_cache',budget,512,256)
        vcfg,vpath,videntity=vsource.source_model(model,'tracker')
        if videntity['V']!=binding['V'] or videntity['V_files']!=binding['V_files']:
            raise ValueError('加载时pathwise权重身份发生变化')
        vt=AutoTokenizer.from_pretrained(vpath,local_files_only=True)
        vn=TrackerVerifier.from_pretrained(vpath,local_files_only=True).to(device).eval()
        verify=Verifier(vn,vt,vcfg,binding['calibration_biases'],
            {'V':binding['V'],'V_files':binding['V_files'],'calibration':binding['calibration']},
            budget,dest/'verify_cache')
        cases=[]
        for index,row in enumerate(G+R,1):
            path=dest/'cases'/(row['sample_id']+'.json')
            if path.exists():case=read_json(path)
            else:
                case=build_case(row,originals[row['sample_id']],variant,predict,verify);write_json(path,case)
            cases.append(case)
            if index%10==0:print(f'{model} {split} {variant}: {index}/{len(G)+len(R)}',flush=True)
        report=report_for(model,split,variant,cfg,binding,G,R,cases,source)
        report['performance']=dict(seconds=time.perf_counter()-began,actual_generate_calls=predict.calls,
            actual_verify_calls=verify.calls,generated_tokens=predict.tokens,cache_hits=predict.hits+verify.hits,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),device=device,
            free_memory_before_bytes=free,total_memory_bytes=total,
            scope='当前会话，含共享GPU干扰及缓存；完整历史消耗见共享账本')
        write_json(dest/'summary.json',report)
    return review(model,split,variant)


def review(model,split,variant):
    cfg,binding,_,G,R,originals,source=inputs(model,split,variant)
    dest=directory(model,split,variant)
    if read_json(dest/'binding.json')!=binding:raise ValueError('重放身份不符')
    cases=[]
    for row in G+R:
        saved=read_json(dest/'cases'/(row['sample_id']+'.json'))
        pending=[];verification_queue=[]
        for route in saved['routes'].values():
            for rnd in route['rounds']:
                pool=[route['candidates'][i] for i in rnd['candidate_indices']]
                if rnd['request']:
                    prefix=rnd['detail']['prefix'];suffix=[]
                    for c in pool:
                        suffix.append(Prediction(' '.join(c['prediction']['text'].split()[len(prefix):]),
                                                 c['prediction']['generated_tokens'],c['prediction']['failure']))
                        if c['prediction']['failure'] is None:
                            tokens=c['prediction']['text'].split()[len(prefix):]
                            if not tokens or any(t not in ('up','down','left','right') for t in tokens):raise ValueError('候选动作语法失效')
                            if rnd['detail']['forbidden_first'] is not None and tokens[0]==rnd['detail']['forbidden_first']:raise ValueError('首步禁向失效')
                            if len(c['prediction']['text'].split())>72:raise ValueError('候选路径过长')
                    pending.append((rnd['request'],suffix))
                for c in pool:
                    if c['prediction']['failure'] is None:verification_queue.append(c)
        def replay(prompt,**kwargs):
            request,values=pending.pop(0)
            if prompt!=request['prompt'] or kwargs!=request['options']:raise ValueError('生成请求重放不同')
            return values
        def verify(grid,text):
            c=verification_queue.pop(0)
            if text!=c['prediction']['text']:raise ValueError('验证顺序重放不同')
            v=c['verification'];return Prediction(**v['prediction']),v['detail']
        rebuilt=build_case(row,originals[row['sample_id']],variant,replay,verify)
        if pending or verification_queue or rebuilt!=saved:raise ValueError('候选/轮次/选择/真值评分重放不同')
        cases.append(rebuilt)
    expected=report_for(model,split,variant,cfg,binding,G,R,cases,source)
    actual=read_json(dest/'summary.json')
    if expected!={k:v for k,v in actual.items() if k!='performance'}:raise ValueError('指标汇总重放不同')
    result=dict(status='passed',method=METHOD,model=model,split=split,variant=variant,gpu_calls=0,
                checked_cases=len(cases),checked_routes=len(cases)*4,independent_samples=200)
    write_json(dest/'review.json',result);return result


def export(name,rows):
    fields=sorted({k for r in rows for k,v in r.items() if not isinstance(v,(dict,list))})
    stream=io.StringIO();writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader()
    for r in rows:writer.writerow({k:v for k,v in r.items() if k in fields})
    (RESULTS/name).write_text(stream.getvalue())


def summarize(models,split,variants):
    reports={m:{v:read_json(directory(m,split,v)/'summary.json') for v in variants} for m in models}
    value=dict(method=METHOD,split=split,models=reports,requested_variants=list(variants),
               complete_for_requested=True,full_two_variant_comparison=set(variants)==set(VARIANTS))
    value['full_two_variant_comparison']={'single6','iterative3'}.issubset(variants)
    value['full_three_variant_comparison']=set(variants)==set(VARIANTS)
    for new,base in [('single6','single3'),('iterative3','single3'),('iterative3','single6')]:
        comparisons={}
        if {new,base}.issubset(variants):
            for model in models:
                comparisons[model]={}
                _,_,_,G,R,_,_=inputs(model,split,new)
                for panel,rows in [('generated',G),('controlled_repair',R)]:
                    comparisons[model][panel]={}
                    a={r['sample_id']:read_json(directory(model,split,new)/'cases'/(r['sample_id']+'.json')) for r in rows}
                    b={r['sample_id']:read_json(directory(model,split,base)/'cases'/(r['sample_id']+'.json')) for r in rows}
                    for feedback in FEEDBACK:
                        for strategy in STRATEGIES:
                            key=feedback+'_'+strategy
                            comparisons[model][panel][key]=paired(list(a.values()),lambda c:c['outcomes'][key]['success'],lambda c:b[c['sample_id']]['outcomes'][key]['success'])
        value[new+'_vs_'+base]=comparisons
    write_json(RESULTS/f'summary_{split}.json',value)
    metric_rows=[];error_rows=[];verification_rows=[];candidate_v_rows=[];pool_rows=[];round_rows=[];cost_rows=[]
    for model,configs in reports.items():
        for variant,report in configs.items():
            identity=dict(model=model,variant=variant)
            cost_rows.append(dict(**identity,**report.get('performance',{})))
            for panel,v in [('fixed_C140',report['fixed_verification']),('generated_G60',report['panels']['generated']['verification']),('controlled_invalid80',report['panels']['controlled_repair']['verification'])]:
                for verifier,metrics in v.items():verification_rows.append(dict(**identity,panel=panel,verifier=verifier,**metrics))
            for panel,body in report['panels'].items():
                metric_rows.append(dict(**identity,panel=panel,feedback='offline',strategy='direct',**body['direct']))
                for feedback,route in body['feedback_routes'].items():
                    for strategy,metrics in route['repairs'].items():
                        header=dict(**identity,panel=panel,feedback=feedback,strategy=strategy)
                        metric_rows.append({**header,**metrics})
                        for reason,stats in metrics['by_group']['original_error'].items():error_rows.append(dict(**header,error=reason,**stats))
                        for number,stats in metrics['rounds'].items():round_rows.append(dict(**header,round=int(number),**stats))
                        pool_rows.append(dict(**header,**body['pool_diagnostics'][feedback][strategy]))
                        v=body['candidate_verification'][feedback][strategy]
                        if v:
                            for verifier,stats in v.items():candidate_v_rows.append(dict(**header,round='all',verifier=verifier,**stats))
                        for number,rnd in metrics['rounds'].items():
                            if rnd['candidate_verification']:
                                for verifier,stats in rnd['candidate_verification'].items():candidate_v_rows.append(dict(**header,round=number,verifier=verifier,**stats))
    for name,rows in [('metrics',metric_rows),('by_error',error_rows),('verification',verification_rows),
                      ('candidate_verification',candidate_v_rows),('pool_diagnostics',pool_rows),('rounds',round_rows),('costs',cost_rows)]:
        export(f'{name}_{split}.csv',rows)
    return dict(method=METHOD,split=split,models=models,variants=variants,complete_for_requested=True,
                full_two_variant_comparison={'single6','iterative3'}.issubset(variants),
                full_three_variant_comparison=set(variants)==set(VARIANTS))


def prepare(models,variants):
    from transformers import AutoTokenizer
    from ..repair_first_action_v3.constraints import ActionGrammar
    entries=read_json(ROOT/'manifests/gpu_budget_total.json')['entries']
    if any(e['status']=='running' for e in entries):raise ValueError('GPU账本有未结会话，请先核对；准备不访问GPU')
    hours=sum(e.get('wall_seconds',0) for e in entries)/3600
    if hours>=20:raise ValueError('全项目GPU预算已用尽')
    output=dict(status='ready',method=METHOD,gpu_calls=0,gpu_hours_used=hours,models={})
    for model in models:
        output['models'][model]={}
        for split in SPLITS:
            for variant in variants:
                _,binding,gpath,G,R,cases,_=inputs(model,split,variant)
                tokenizer=AutoTokenizer.from_pretrained(gpath,local_files_only=True)
                for direction in (None,'up','down','left','right'):ActionGrammar(tokenizer,72,direction)
                from ..repair_first_action_v3.policy import repair_prefix
                # 只分词真实提示，检查源原路径概率，不创建torch模型、不访问CUDA。
                from ..repair_candidaterank_after_multitask_v3.selection import valid_score
                for row in G+R:
                    c=cases[row['sample_id']]
                    if not c['self_verification']['prediction']['failure'] and valid_score(c['self_verification']) is None:
                        raise ValueError('冻结原候选缺少模型概率')
                    for feedback in (c['self_verification']['effective_label'],c['executor_feedback']):
                        def probe(prompt,**kwargs):
                            if len(tokenizer(prompt,truncation=False)['input_ids'])>512:raise ValueError('初始修复提示超出512token')
                            word='down' if kwargs.get('forbidden_first')=='up' else 'up'
                            return Prediction(word,1)
                        repair_prefix(grid_from_record(row),Prediction(**c['initial']),feedback,'avoid',probe,72)
                value=dict(status='ready',fingerprint=binding['fingerprint'],G=len(G),C=140,R=len(R),gpu_calls=0)
                output['models'][model][split+'_'+variant]=value
    write_json(RESULTS/'preflight.json',output);return output


def import_single3(model,split):
    """只用iterative3第一轮的真实预测做单轮重放，绝不加载神经模型。"""
    cfg,binding,_,G,R,originals,source=inputs(model,split,'single3')
    parent=directory(model,split,'iterative3');dest=directory(model,split,'single3')
    _,parent_binding,_,_,_,_,_=inputs(model,split,'iterative3')
    if read_json(parent/'binding.json')!=parent_binding or read_json(parent/'review.json')['status']!='passed':
        raise ValueError('需要身份一致且已复核的iterative3第一轮；也可由用户正式运行single3')
    if (dest/'binding.json').exists() and read_json(dest/'binding.json')!=binding:
        raise ValueError('single3已有其他身份，禁止覆盖')
    if (dest/'summary.json').exists():return review(model,split,'single3')
    if split!='dev':
        marker=RESULTS/model/'test_usage_single3.json'
        usage=dict(method=METHOD,variant='single3',config=recipe(),sources=sources(),dataset=sha256(MANIFEST))
        if marker.exists() and read_json(marker)!=usage:raise ValueError('single3测试身份已改变')
        write_json(marker,usage)
    began=time.perf_counter();cases=[];files={}
    for row in G+R:
        path=parent/'cases'/(row['sample_id']+'.json');old=read_json(path);files[str(path.relative_to(ROOT))]=sha256(path)
        pending=[];verification_queue=[]
        for route in old['routes'].values():
            if not route['rounds']:continue
            rnd=route['rounds'][0];pool=[route['candidates'][i] for i in rnd['candidate_indices']]
            if rnd['request']:
                prefix=rnd['detail']['prefix']
                values=[Prediction(' '.join(c['prediction']['text'].split()[len(prefix):]),c['prediction']['generated_tokens'],c['prediction']['failure']) for c in pool]
                pending.append((rnd['request'],values))
            verification_queue.extend(c for c in pool if c['prediction']['failure'] is None)
        def predict(prompt,**kwargs):
            request,values=pending.pop(0)
            if prompt!=request['prompt'] or kwargs!=request['options']:raise ValueError('第一轮生成协议不同，不能CPU复用')
            return values
        def verify(grid,text):
            c=verification_queue.pop(0)
            if c['prediction']['text']!=text:raise ValueError('第一轮候选验证顺序不符')
            v=c['verification'];return Prediction(**v['prediction']),v['detail']
        case=build_case(row,originals[row['sample_id']],'single3',predict,verify)
        if pending or verification_queue:raise ValueError('第一轮未完整重放')
        for key,route in case['routes'].items():
            expected=old['routes'][key]['rounds'][0]['final_prediction'] if old['routes'][key]['rounds'] else old['initial']
            if route['prediction']!=expected:raise ValueError('single3不等于现有第一轮')
        write_json(dest/'cases'/(row['sample_id']+'.json'),case);cases.append(case)
    write_json(dest/'binding.json',binding)
    report=report_for(model,split,'single3',cfg,binding,G,R,cases,source)
    report['performance']=dict(actual_generate_calls=0,actual_verify_calls=0,gpu_seconds=0,
        cpu_import_seconds=time.perf_counter()-began,gpu_cost_measured=False,
        scope='CPU精确复用iterative3已记录的真实第一轮；single3独立GPU成本未测量，不能解释为方法零成本')
    write_json(dest/'summary.json',report)
    write_json(dest/'import_provenance.json',dict(source_variant='iterative3',source_fingerprint=parent_binding['fingerprint'],
        source_case_hashes=files,gpu_calls=0,exact_first_round_predictions=True))
    return review(model,split,'single3')


def main():
    parser=argparse.ArgumentParser(description='pathwise验证后的单轮三/六候选与两轮三候选；无需训练')
    parser.add_argument('command',choices=['prepare','import-single3','evaluate','test','review','summarize'])
    parser.add_argument('--models',nargs='+',choices=model_keys(),default=['t5_base'])
    parser.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=list(VARIANTS))
    parser.add_argument('--split',choices=SPLITS)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--min-free-gib',type=float,default=4.)
    args=parser.parse_args()
    if not math.isfinite(args.min_free_gib) or args.min_free_gib<0:parser.error('--min-free-gib必须非负且有限')
    if len(set(args.models))!=len(args.models) or len(set(args.variants))!=len(args.variants):parser.error('模型和配置不能重复')
    if args.command=='prepare':print(prepare(args.models,args.variants),flush=True);return
    if args.command=='import-single3':
        for split in ((args.split,) if args.split else SPLITS):
            for model in args.models:print(import_single3(model,split),flush=True)
        return
    splits=(args.split,) if args.split else ('test_id','test_ood') if args.command=='test' else ('dev',)
    for split in splits:
        for model in args.models:
            for variant in args.variants:
                if args.command in ('evaluate','test'):print(run(model,split,variant,args.device,args.min_free_gib),flush=True)
                elif args.command=='review':print(review(model,split,variant),flush=True)
        print(summarize(args.models,split,args.variants),flush=True)
