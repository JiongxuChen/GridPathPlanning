"""作用域适配v3评分与台账；不改写基线源码。"""
from contextlib import contextmanager
from dataclasses import asdict
import time
from ..baseline_v3 import evaluation
from ..baseline_v3.data import ROOT,MANIFEST,SPLITS,load
from ..experiments.data import canonical_row
from ..experiments.verifiers import validate as validate_structured
from ..training_config import read_json,write_json,sha256,model_keys
from ..planning import protocol
from ..verify_levels.representation import render
from . import method_for
from .verification import Verifier
from .model import TrackerVerifier
from . import config


def freeze_development(method,write=True,models=None):
    name=method_for(method)
    total=read_json(ROOT/f'results/{name}/summary_dev.json')
    if not total['complete'] or (models is not None and set(models)!=set(total['models'])):
        raise ValueError('先完成所选模型的v3开发评价；无性能门槛')
    baseline_lock=read_json(ROOT/'configs/v3/primary_model.json')
    if baseline_lock['selected']['model']!='t5_base':raise ValueError('本组Part 2主模型事先固定为baseline v3选择的T5-base')
    result={'method':name,'selected':{'model':'t5_base'},
            'candidates':[{'model':m,'dev_fingerprint':total['models'][m]['fingerprint']} for m in model_keys() if m in total['models']],
            'baseline_dev_selection':sha256(ROOT/'configs/v3/primary_model.json'),
            'selection':'T5-base固定主线；其他模型仅补充；等级/消融全部报告，无测试选模和性能门槛'}
    path=ROOT/f'configs/{name}/primary_model.json'
    if write:
        if path.exists() and read_json(path)!=result and (ROOT/f'manifests/test_usage_{name}.json').exists():
            raise ValueError('测试已开始，不得改变开发身份或模型集合')
        write_json(path,result)
    return result


def enrich_report(base_report,model,cfg,data,split,cases,fixed,binding,ledger):
    from ..planning.verification import metrics
    report=base_report(model,cfg,data,split,cases,fixed,binding,ledger)
    report['weight_lineage']={'source_protocol':'v3','V_training_fingerprint':binding.get('V'),
        'training_policy':'fresh_original_encoder_fixed_three_epochs','V_records':1000,'V_updates':750}
    by_id={c['sample_id']:c for c in cases}
    panels={'fixed_C140':(data[split+'_verify'],fixed)}
    for panel,key in [('generated_G60','generate'),('controlled_C_invalid80','repair_seeds')]:
        selected=[by_id[r['sample_id']] for r in data[split+'_'+key]]
        rows=[canonical_row({**r,'task':'VERIFY','candidate_plan':protocol.actions_of(c['initial']['text'])})
              for r,c in zip(data[split+'_'+key],selected,strict=True)]
        panels[panel]=(rows,selected)
    diagnostics={name:metrics(rows,[{'prediction':c['self_verification']['prediction'],
                                   'detail':c['self_verification']['detail']} for c in selected])
                 for name,(rows,selected) in panels.items()}
    report['structured_verifier_diagnostics']=diagnostics['fixed_C140']
    report['derived_verifier_diagnostics']={k:v for k,v in diagnostics.items() if k!='fixed_C140'}
    from ..coordinate_verifier.targets import coordinate_metrics
    report['multitask_model']={'representation':'raw_grid_numbered_actions_and_typed_static_copies',
        'auxiliary_weight':cfg['auxiliary_weight'],'spatial_auxiliary_weight':cfg['spatial_auxiliary_weight'],
        'coordinate_source_in_prediction':'learned_displacement_recurrence',
        'computed_state_in_input':False,'executor_used_in_model_prediction':False,
        'geometric_rule_facts_precomputed':False,'new_training_records':0,'decoder':'local_greedy',
        'T5_context_residual_bound':.5,'typed_input_channels':['start','goal','obstacles','action_ids']}
    report['auxiliary_coordinate_metrics']={n:coordinate_metrics(r,c) for n,(r,c) in panels.items()}
    report['state_diagnostics']={n:state_metrics(r,c) for n,(r,c) in panels.items()}
    report['spatial_auxiliary_diagnostics']={n:spatial_metrics(r,c) for n,(r,c) in panels.items()}
    report['research_protocol']={'tests_previously_inspected':True,'fresh_blind_test':False,
        'configuration_fixed_before_this_training':True,'checkpoint_selection':'fixed_third_epoch_latest'}
    return report


@contextmanager
def active(method):
    name=method_for(method)
    original_report=evaluation.report_for
    key='format'
    changes=[
             (evaluation,'prompt',lambda method,grid,candidate:render(grid,candidate,key)),
             (evaluation,'validate',lambda method,candidate,pred,detail:validate_structured('structured_v3',candidate,pred,detail)),
             (evaluation,'evaluation_binding',config.evaluation_binding),
             (evaluation,'select_primary',freeze_development),
             (evaluation,'report_for',lambda *args:enrich_report(original_report,*args))]
    originals=[(module,name,getattr(module,name)) for module,name,_ in changes]
    try:
        for module,name,value in changes:setattr(module,name,value)
        yield
    finally:
        for module,name,value in reversed(originals):setattr(module,name,value)


def run(method,model,split='dev'):
    """正式推理入口；仅用户通过命令启动。"""
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from ..training_helpers import require_gpu,seed_everything
    from ..evaluation import Predictor
    name=method_for(method)
    if split not in SPLITS:raise ValueError('未知分区')
    if split!='dev':
        lock=ROOT/f'configs/{name}/primary_model.json'
        if not lock.exists() or read_json(lock)!=freeze_development(name,False):raise ValueError('先完成v3开发评价并冻结同一模型集合')
        if model not in {c['model'] for c in read_json(lock)['candidates']}:raise ValueError('模型不在开发冻结集合内')
    cfg,vcfg,binding,gpath,vpath=config.evaluation_binding(name,model,split)
    directory=evaluation.directory_for(name,model,split)
    if (directory/'binding.json').exists() and read_json(directory/'binding.json')!=binding:raise ValueError('不能复用不同来源的v3评价记录')
    write_json(directory/'binding.json',binding)
    if (directory/'summary.json').exists():return read_json(directory/'summary.json')
    if split!='dev':
        marker=ROOT/f'manifests/test_usage_{name}.json'
        value={'method':name,'dataset':sha256(MANIFEST),'dev_selection':sha256(ROOT/f'configs/{name}/primary_model.json')}
        if marker.exists() and read_json(marker)!=value:raise ValueError('测试开始后不能更改数据或开发冻结')
        write_json(marker,value)
    require_gpu(cfg)
    with config.budget(name,model,split) as resource,active(name):
        seed_everything(42);torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        gt=AutoTokenizer.from_pretrained(gpath,local_files_only=True)
        vt=AutoTokenizer.from_pretrained(vpath,local_files_only=True)
        gn=AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to('cuda').eval()
        vn=TrackerVerifier.from_pretrained(vpath,local_files_only=True).to('cuda').eval()
        v=Verifier(vn,vt,vcfg,resource,directory/'verify_cache')
        g=Predictor(gn,gt,cfg,resource,directory/'generate_cache')
        data=load([split+'_'+key for key in ('generate','verify','repair_seeds','samples','records')])
        report=evaluation.evaluate_with_predictors(model,cfg,data,split,g,v,directory,binding)
        report['performance']={'seconds':time.perf_counter()-began,'actual_generate_calls':g.calls,'actual_verify_calls':v.calls,
            'cache_hits':g.hits+v.hits,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_policy':'reset_before_each_method_model_split'}
        write_json(directory/'summary.json',report)
    return report


def state_metrics(rows,cases):
    """只在离线评分计算漂移；不回填任何神经预测。"""
    from ..coordinate_verifier.targets import coordinate_targets
    from ..data_schema import grid_from_record
    by_id={c['sample_id']:c for c in cases};errors=[];decisive=[];missing=0;learned=None
    for row in rows:
        detail=by_id[row['sample_id']]['self_verification']['detail']
        learned=detail.get('learned_displacement_vectors',learned)
        pred=detail.get('continuous_coordinate_predictions')
        target=coordinate_targets(grid_from_record(row),row['candidate_plan'],row['trace_labels'])
        if pred is None:missing+=1;continue
        last=max(i for i,t in enumerate(row['trace_labels']) if t!=-100)
        for i,(r,c) in enumerate(zip(target['row_labels'],target['col_labels'],strict=True)):
            if r==-100:continue
            value=abs(pred[i][0]-(r-1))+abs(pred[i][1]-(c-1))
            errors.append(value)
            if i==last:decisive.append(value)
    return {'supervised_positions':len(errors),'mean_L1_coordinate_error':sum(errors)/len(errors) if errors else None,
            'decisive_positions':len(decisive),'decisive_mean_L1_error':sum(decisive)/len(decisive) if decisive else None,
            'missing_cases':missing,'action_order':['up','down','left','right','unknown'],
            'learned_displacement_vectors':learned,'truth_used_only_offline':True}


def evaluate_dev(network,tokenizer,rows,cfg,resource):
    from ..planning.verification import metrics
    from ..data_schema import grid_from_record
    from ..coordinate_verifier.targets import coordinate_metrics
    verifier=Verifier(network,tokenizer,cfg,resource);predictions=[];cases=[]
    for row in rows:
        p,detail=verifier(grid_from_record(row),row['candidate_plan'])
        predictions.append({'sample_id':row['sample_id'],'prediction':asdict(p),'detail':detail})
        cases.append({'sample_id':row['sample_id'],'self_verification':{'detail':detail}})
    # binding_for固定前140=C140，后60=baseline G60派生；两组单独报告。
    panels={'C140':(rows[:140],predictions[:140],cases[:140]),
            'G60':(rows[140:],predictions[140:],cases[140:])}
    return {'count':len(rows),'metrics':metrics(rows,predictions),'predictions':predictions,
            'panels':{n:{'count':len(r),'metrics':metrics(r,p),'coordinate_metrics':coordinate_metrics(r,c),
                         'state_diagnostics':state_metrics(r,c),'spatial_auxiliary_diagnostics':spatial_metrics(r,c)} for n,(r,p,c) in panels.items() if r}}


def train(method,model,pilot=False):
    from .training import run
    return run(method_for(method),model,pilot=pilot)


def spatial_metrics(rows,cases):
    """空间头0.5阈值仅作离线诊断，最终判定仍为六类logits贪心首错。"""
    from ..coordinate_verifier.targets import coordinate_targets
    from ..data_schema import grid_from_record
    by_id={c['sample_id']:c for c in cases}
    counts={k:dict(positive=0,negative=0,true_positive=0,true_negative=0,false_positive=0,false_negative=0,missing=0)
            for k in ('obstacle_pair','boundary')}
    def add(key,truth,probability):
        c=counts[key];c['positive' if truth else 'negative']+=1
        if probability is None:c['missing']+=1;return
        predicted=probability>=.5
        c[('true_' if predicted==bool(truth) else 'false_')+('positive' if predicted else 'negative')]+=1
    for row in rows:
        grid=grid_from_record(row);target=coordinate_targets(grid,row['candidate_plan'],row['trace_labels'])
        detail=by_id[row['sample_id']]['self_verification']['detail']
        b=detail.get('boundary_probabilities');o=detail.get('obstacle_match_probabilities')
        for i,(r,c) in enumerate(zip(target['row_labels'],target['col_labels'],strict=True)):
            if r==-100:continue
            point=(r-1,c-1)
            add('boundary',not (0<=point[0]<6 and 0<=point[1]<6),b[i] if b is not None else None)
            for j,obstacle in enumerate(sorted(grid.obstacles)):
                add('obstacle_pair',point==obstacle,o[i][j] if o is not None else None)
    for c in counts.values():
        n=c['positive']+c['negative']
        c.update(accuracy=(c['true_positive']+c['true_negative'])/n if n else None,
                 recall=c['true_positive']/c['positive'] if c['positive'] else None,
                 specificity=c['true_negative']/c['negative'] if c['negative'] else None)
    return {'heads':counts,'threshold':.5,'threshold_used_for_final_verdict':False,'truth_used_only_offline':True}
