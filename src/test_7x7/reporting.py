"""与6×6同口径的细分导出及跨尺寸描述性比较；不使用7×7选参。"""
from collections import Counter
from pathlib import Path
import csv,io
from baseline.common.training_config import ROOT,read_json,write_json
from baseline.common.metrics import aggregate_verification_metrics,parse_verification_label
from baseline.common.data_schema import grid_from_record
from baseline.common.executor import execute
from baseline.common.inference import Prediction,score_path
from baseline.common.types import ACTION_DELTAS
from test_7x7.data import SPLITS,load
from improve_verify.pathwise_study import VARIANTS
from improve_repair.iterative_repair import VARIANTS as REPAIR_VARIANTS
from test_7x7 import config


def verify_metrics(records,cases):
    truth=[r['row']['target_text'] for r in records]
    text=[c['prediction']['text'] if c['prediction']['failure'] is None else '' for c in cases]
    m=aggregate_verification_metrics(truth,text)
    m['interface_failure_count']=sum(c['prediction']['failure'] is not None for c in cases)
    m['valid_false_invalid_count']=sum(t=='valid' and p!='valid' for t,p in zip(truth,text))
    m['valid_false_invalid_rate']=m['valid_false_invalid_count']/m['valid_count'] if m['valid_count'] else None
    m['invalid_detected_count']=sum(t!='valid' and (v:=parse_verification_label(p)) is not None and not v.valid for t,p in zip(truth,text))
    m['invalid_detection_recall']=m['invalid_detected_count']/m['invalid_count'] if m['invalid_count'] else None
    m['confusion']=dict(Counter(('valid' if t=='valid' else 'invalid')+'->'+('format_error' if parse_verification_label(p) is None else 'valid' if p=='valid' else 'invalid') for t,p in zip(truth,text)))
    outcomes=Counter()
    for t,p in zip(truth,text):
        a,b=parse_verification_label(t),parse_verification_label(p)
        if a.valid:continue
        key='format_error' if b is None else 'missed_invalid' if b.valid else 'premature_error' if b.step<a.step else 'late_error' if b.step>a.step else 'right_step_wrong_type' if b.reason!=a.reason else 'joint_correct'
        outcomes[key]+=1
    m['invalid_diagnosis_outcomes']=dict(outcomes)
    from baseline.planning.protocol import TAGS
    m['tag_confusion']=dict(Counter(TAGS[t]+'->'+TAGS[p] for item,case in zip(records,cases)
        for t,p in zip(item['row']['trace_labels'],case['detail'].get('tags',[])) if t!=-100))
    invalid=[(parse_verification_label(t),parse_verification_label(p)) for t,p in zip(truth,text) if t!='valid']
    later=[(a,b) for a,b in invalid if a.step>1]
    m['later_error_localization']={'count':len(later),'correct_count':sum(b is not None and not b.valid and b.step==a.step for a,b in later)}
    m['constant_step1_reference']={'invalid_count':len(invalid),'unconditional_accuracy':sum(a.step==1 for a,b in invalid)/len(invalid) if invalid else None,
        'classification_conditioned_accuracy':sum(a.step==1 and b is not None and not b.valid for a,b in invalid)/len(invalid) if invalid else None}
    m['by_candidate_length']={}
    for bucket,predicate in [('0-4',lambda n:n<=4),('5-7',lambda n:5<=n<=7),('8+',lambda n:n>=8)]:
        idx=[i for i,r in enumerate(records) if predicate(len(r['row']['candidate_plan']))]
        m['by_candidate_length'][bucket]=aggregate_verification_metrics([truth[i] for i in idx],[text[i] for i in idx]) if idx else {'count':0}
    return m

def coordinate_metrics(records,cases):
    # 离线标签可覆盖坐标7，不修改八类辅助头，也不裁剪真值到6。
    total=pair=row_ok=col_ok=outside=decisions=decisive_pair=continuous_n=0;error=l1=decisive_l1=0.;decisive_continuous=0;missing=0;learned=None
    for item,case in zip(records,cases):
        row=item['row'];r,c=row['start'];targets=[]
        for i,action in enumerate(row['candidate_plan']):
            delta=ACTION_DELTAS.get(action)
            if delta is not None:r+=delta[0];c+=delta[1]
            if row['trace_labels'][i]!=-100 and delta is not None and row['trace_labels'][i]!=3:targets.append((i,[r,c]))
        if row['trace_labels'][-1] in (4,5):targets.append((len(row['candidate_plan']),[r,c]))
        detail=case['detail'];predicted=detail.get('coordinate_predictions');continuous=detail.get('continuous_coordinate_predictions')
        last=max(i for i,t in enumerate(row['trace_labels']) if t!=-100)
        learned=detail.get('learned_displacement_vectors',learned)
        if predicted is None:missing+=1
        for i,target in targets:
            total+=1;outside+=any(x not in range(-1,7) for x in target)
            correct=predicted is not None and predicted[i]==target
            pair+=correct
            row_ok+=predicted is not None and predicted[i][0]==target[0]
            col_ok+=predicted is not None and predicted[i][1]==target[1]
            if i==last:decisions+=1;decisive_pair+=correct
            if continuous is not None:
                error+=sum((x-y)**2 for x,y in zip(continuous[i],target));continuous_n+=1
                e=sum(abs(x-y) for x,y in zip(continuous[i],target));l1+=e
                if i==last:decisive_l1+=e;decisive_continuous+=1
    return {'supervised_positions':total,'row_correct':row_ok,'col_correct':col_ok,'row_accuracy':row_ok/total if total else None,'col_accuracy':col_ok/total if total else None,
        'mean_L1_coordinate_error':l1/continuous_n if continuous_n else None,'decisive_mean_L1_error':decisive_l1/decisive_continuous if decisive_continuous else None,
        'learned_displacement_vectors':learned,'pair_correct':pair,'pair_accuracy':pair/total if total else None,
        'decisive_positions':decisions,'decisive_pair_correct':decisive_pair,'decisive_pair_accuracy':decisive_pair/decisions if decisions else None,
        'outside_frozen_auxiliary_bins':outside,'frozen_auxiliary_bins':list(range(-1,7)),
        'continuous_coordinate_mse':error/(continuous_n*2) if continuous_n else None,'missing_predictions':missing,'truth_used_only_offline':True}

def spatial_metrics(records,cases):
    counts={k:dict(positive=0,negative=0,true_positive=0,true_negative=0,false_positive=0,false_negative=0,missing=0) for k in ('obstacle_pair','boundary')}
    def add(key,truth,probability):
        x=counts[key];x['positive' if truth else 'negative']+=1
        if probability is None:x['missing']+=1;return
        predicted=probability>=.5
        x[('true_' if predicted==bool(truth) else 'false_')+('positive' if predicted else 'negative')]+=1
    for item,case in zip(records,cases):
        row=item['row'];grid=grid_from_record(row);r,c=grid.start;targets=[]
        for i,action in enumerate(row['candidate_plan']):
            delta=ACTION_DELTAS.get(action)
            if delta is not None:r+=delta[0];c+=delta[1]
            if row['trace_labels'][i]!=-100 and delta is not None and row['trace_labels'][i]!=3:targets.append((i,(r,c)))
        if row['trace_labels'][-1] in (4,5):targets.append((len(row['candidate_plan']),(r,c)))
        detail=case['detail'];b=detail.get('boundary_probabilities');o=detail.get('obstacle_match_probabilities')
        for i,point in targets:
            add('boundary',not (0<=point[0]<grid.rows and 0<=point[1]<grid.cols),b[i] if b is not None else None)
            for j,obstacle in enumerate(sorted(grid.obstacles)):add('obstacle_pair',point==obstacle,o[i][j] if o is not None else None)
    for x in counts.values():
        n=x['positive']+x['negative'];x.update(accuracy=(x['true_positive']+x['true_negative'])/n if n else None,
            recall=x['true_positive']/x['positive'] if x['positive'] else None,specificity=x['true_negative']/x['negative'] if x['negative'] else None)
    return {'heads':counts,'threshold':.5,'threshold_used_for_final_verdict':False,'truth_used_only_offline':True}


def verification_report_for(model,split,variant,geometry,records,cases):
    panels={};coordinates={};spatial={}
    for panel in ('C140','G60','C_invalid80'):
        idx=[i for i,r in enumerate(records) if r['panel']==('C140' if panel=='C_invalid80' else panel) and (panel!='C_invalid80' or not r['row']['is_valid'])]
        selected=[records[i] for i in idx];chosen=[cases[i] for i in idx]
        panels[panel]=verify_metrics(selected,chosen);coordinates[panel]=coordinate_metrics(selected,chosen)
        spatial[panel]=spatial_metrics(selected,chosen) if VARIANTS[variant].tracker else {'applicable':False,'reason':'无空间辅助头'}
        for name,predicate in [('hard_invalid',lambda r:not r['row']['is_valid'] and r['row'].get('unchecked_endpoint_is_goal',False)),
            ('ordinary_invalid',lambda r:not r['row']['is_valid'] and not r['row'].get('unchecked_endpoint_is_goal',False)),
            ('valid_shortest',lambda r:r['row']['is_valid'] and len(r['row']['candidate_plan'])==r['row']['shortest_distance']),
            ('valid_nonoptimal',lambda r:r['row']['is_valid'] and len(r['row']['candidate_plan'])>r['row']['shortest_distance'])]:
            ids=[i for i,r in enumerate(selected) if predicate(r)]
            if name.endswith('invalid') and panel=='G60':panels[panel][name]={'count':0,'applicable':False};continue
            panels[panel][name]=verify_metrics([selected[i] for i in ids],[chosen[i] for i in ids]) if ids else {'count':0}
    return {'model':model,'split':split,'variant':variant,'geometry':geometry,'count':200,'panels':panels,
            'coordinate_diagnostics':coordinates,'state_diagnostics':coordinates if VARIANTS[variant].tracker else {p:{'applicable':False,'reason':'无递推连续状态'} for p in panels},'spatial_auxiliary_diagnostics':spatial,'tracker':VARIANTS[variant].tracker,'calibrated':VARIANTS[variant].calibrated,
            'selection':'frozen_6x6_dev_configuration','executor_used_in_prediction':False,'training_records':0}

def export(name,rows):
    if not rows:return
    fields=sorted({k for r in rows for k,v in r.items() if not isinstance(v,(dict,list))})
    path=config.RESULTS/name;path.parent.mkdir(parents=True,exist_ok=True)
    stream=io.StringIO();writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader()
    for r in rows:writer.writerow({k:v for k,v in r.items() if k in fields})
    path.write_text(stream.getvalue())

def summarize(models=None,improvement_models=None,splits=None,geometry='size_aware',variants=None):
    metrics=[];verification=[];by_error=[];pool=[];candidates=[];rounds=[];costs=[];status=[];paired=[];strata=[]
    for stage in ('baseline','verify','repair'):
        for p in sorted((config.RESULTS/stage).rglob('summary.json')):
            r=read_json(p);head={'stage':stage,'model':r['model'],'split':r['split'],'geometry':r.get('geometry','not_applicable'),'variant':r.get('variant','baseline')}
            status.append({**head,'summary':str(p.relative_to(ROOT))})
            if r.get('performance'):costs.append({**head,**r['performance']})
            for panel,groups in r.get('transfer_strata',{}).items():
                for label,body in groups.items():
                    strata.append({**head,'panel':panel,'stratum':label,'route':'direct',**body['direct']})
                    for route,m in body['routes'].items():strata.append({**head,'panel':panel,'stratum':label,'route':route,**m})
            if stage=='verify':
                for panel,m in r['panels'].items():
                    verification.append({**head,'panel':panel,'verifier':'self',**m})
                    for error,x in m['by_reason'].items():by_error.append({**head,'panel':panel,'metric':'verification','error':error,**x})
                continue
            for panel,body in r['panels'].items():
                metrics.append({**head,'panel':panel,'feedback':'offline','strategy':'direct',**body['direct']})
                for v,m in body['verification'].items():verification.append({**head,'panel':panel,'verifier':v,**m})
                for feedback,route in body['feedback_routes'].items():
                    for strategy,m in route['repairs'].items():
                        h={**head,'panel':panel,'feedback':feedback,'strategy':strategy};metrics.append({**h,**m})
                        for error,x in m.get('by_group',{}).get('original_error',{}).items():by_error.append({**h,'metric':'repair','error':error,**x})
                        # Baseline detailed error metrics live in the route's grouped report.
                        if stage=='baseline':
                            for error,x in route.get('by_group',{}).get('original_error',{}).items():by_error.append({**h,'metric':'repair','error':error,**x['repairs'][strategy]})
                        if stage=='repair':
                            pool.append({**h,**body['pool_diagnostics'][feedback][strategy]})
                            v=body['candidate_verification'][feedback][strategy]
                            if v:
                                for verifier,x in v.items():candidates.append({**h,'round':'all','verifier':verifier,**x})
                            for n,x in m['rounds'].items():
                                rounds.append({**h,'round':n,**x})
                                if x['candidate_verification']:
                                    for verifier,v in x['candidate_verification'].items():candidates.append({**h,'round':n,'verifier':verifier,**v})
            for panel,key in [('fixed_C140','fixed_verification'),('all_candidates','verification_all_candidates')]:
                for v,m in r[key].items():verification.append({**head,'panel':panel,'verifier':v,**m})
    for split in SPLITS:
        for model in {r['model'] for r in status if r['stage']=='repair'}:
            for geom in {r['geometry'] for r in status if r['stage']=='repair' and r['model']==model}:
                for left,right in [('single3','single6'),('single3','iterative3'),('single6','iterative3')]:
                    roots=[config.RESULTS/'repair'/model/split/geom/v/'cases' for v in (left,right)]
                    if not all(x.exists() for x in roots):continue
                    a={p.stem:read_json(p) for p in roots[0].glob('*.json')};b={p.stem:read_json(p) for p in roots[1].glob('*.json')}
                    if a.keys()!=b.keys() or len(a)!=140:continue
                    for panel,task in [('generated','GENERATE'),('controlled_repair','VERIFY')]:
                        ids={r['sample_id'] for r in load(split)[split+('_generate' if task=='GENERATE' else '_repair_seeds')]}
                        for route in ('self_grammar','self_hard','executor_grammar','executor_hard'):
                            gained=[s for s in ids if b[s]['outcomes'][route]['success'] and not a[s]['outcomes'][route]['success']]
                            lost=[s for s in ids if a[s]['outcomes'][route]['success'] and not b[s]['outcomes'][route]['success']]
                            paired.append({'model':model,'split':split,'geometry':geom,'panel':panel,'route':route,'left':left,'right':right,
                                           'gained':len(gained),'lost':len(lost),'net':len(gained)-len(lost),'denominator':len(ids)})
    for name,rows in [('metrics',metrics),('verification',verification),('by_error',by_error),('pool_diagnostics',pool),
                      ('candidate_verification',candidates),('rounds',rounds),('costs',costs),('paired_budgets',paired),('strata',strata)]:export(name+'.csv',rows)
    comparisons=[]
    for row in metrics:
        if row['stage']=='baseline':ref=ROOT/f'results/baseline/metrics_{"test_id" if row["split"]=="test_single" else "test_ood"}.csv'
        else:ref=ROOT/f'results/improvement_repair_iterative_after_multitask_pathwise/metrics_{"test_id" if row["split"]=="test_single" else "test_ood"}.csv'
        if not ref.exists():continue
        with ref.open() as stream:old=list(csv.DictReader(stream))
        where={'model':row['model'],'panel':row['panel']}
        if row['stage']=='baseline':where.update(verifier='offline_scoring' if row['strategy']=='direct' else row['feedback'],method=row['strategy'])
        else:where.update(variant=row['variant'],feedback=row['feedback'],strategy=row['strategy'])
        match=[r for r in old if all(r.get(k)==v for k,v in where.items())]
        if len(match)!=1:continue
        for key in ('success_rate','feasibility','optimal_success_rate','repair_success_rate'):
            if row.get(key) is None or match[0].get(key) in ('',None):continue
            comparisons.append({k:row[k] for k in ('stage','model','split','geometry','variant','panel','feedback','strategy')}|
                {'metric':key,'grid6':float(match[0][key]),'grid7':row[key],'difference':row[key]-float(match[0][key]),'comparison':'不同环境的描述性尺寸迁移对照，非逐样本配对'})
    for row in verification:
        if row['stage']!='verify':continue
        ref=ROOT/f'results/improvement_verify_multitask_pathwise/verification_{"test_id" if row["split"]=="test_single" else "test_ood"}.csv'
        if not ref.exists():continue
        with ref.open() as stream:old=list(csv.DictReader(stream))
        match=[r for r in old if all(r[k]==row[k] for k in ('model','variant','panel'))]
        if len(match)!=1:continue
        for key in ('macro_f1','classification_accuracy','first_error_localization_accuracy','error_type_accuracy','joint_diagnosis_accuracy'):
            if row.get(key) is None or match[0].get(key) in ('',None):continue
            comparisons.append({k:row[k] for k in ('stage','model','split','geometry','variant','panel')}|
                {'metric':key,'grid6':float(match[0][key]),'grid7':row[key],'difference':row[key]-float(match[0][key]),'comparison':'不同环境的描述性尺寸迁移对照，非逐样本配对'})
    export('comparison_6x6.csv',comparisons)
    models=config.recipe()['baseline_models'] if models is None else models
    improvement_models=config.recipe()['improvement_models'] if improvement_models is None else improvement_models
    splits=list(SPLITS) if splits is None else splits
    variants=list(REPAIR_VARIANTS) if variants is None else variants
    expected={('baseline',m,s,'not_applicable','baseline') for m in models for s in splits}
    expected|={('verify',m,s,geometry,v) for m in improvement_models for s in splits for v in VARIANTS}
    expected|={('repair',m,s,geometry,v) for m in improvement_models for s in splits for v in variants}
    present={(r['stage'],r['model'],r['split'],r['geometry'],r['variant']) for r in status}
    missing=[dict(zip(('stage','model','split','geometry','variant'),x)) for x in sorted(expected-present)]
    value={'test_suite':'test_7x7','completed_for_requested':not missing,'missing_groups':missing,'requested_expected_groups':len(expected),'completed':status,'result_groups':len(status),'new_training_updates':0,'new_calibration_records':0,
           'default_expected_groups':2*(4+4+3),'scope':'baseline四模型；pathwise T5-base四配置；修复三预算，内部两反馈×两策略'}
    write_json(config.RESULTS/'summary.json',value);return value


def path_strata(G,R,cases,cfg):
    """新增行／列的覆盖子组只作离线评分，不筛选正式候选或改变解码。"""
    from baseline.common.evaluation import path_report
    from baseline.common.metrics import aggregate_repair_metrics
    by_id={c['sample_id']:c for c in cases};result={}
    for panel,rows in [('generated',G),('controlled_repair',R)]:
        groups={}
        for row in rows:
            point=tuple(row['start']);visits=6 in point
            for action in row['reference_plan']:
                dr,dc=ACTION_DELTAS[action];point=(point[0]+dr,point[1]+dc);visits|=6 in point
            groups.setdefault('reference_uses_new_coordinate' if visits else 'reference_inside_old_extent',[]).append(row)
        result[panel]={}
        for label,selected in groups.items():
            chosen=[by_id[r['sample_id']] for r in selected]
            direct,original=path_report(selected,[Prediction(**c['initial']) for c in chosen],cfg)
            body={'count':len(selected),'direct':direct,'routes':{}}
            for route in chosen[0]['outcomes']:
                m,final=path_report(selected,[Prediction(**c['outcomes'][route]['prediction']) for c in chosen],cfg)
                body['routes'][route]={**m,**aggregate_repair_metrics(original,final)}
            result[panel][label]=body
    return result
