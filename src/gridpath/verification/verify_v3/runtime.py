"""作用域适配v3评分与台账；不改写baseline和v2方法的源码。"""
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
from . import config


def freeze_development(method,write=True,models=None):
    item=method_for(method)
    total=read_json(ROOT/f'results/{item.name}/summary_dev.json')
    if not total['complete'] or (models is not None and set(models)!=set(total['models'])):
        raise ValueError('先完成所选模型的v3开发评价；无性能门槛')
    baseline_lock=read_json(ROOT/'configs/v3/primary_model.json')
    if baseline_lock['selected']['model']!='t5_base':raise ValueError('本组Part 2主模型事先固定为baseline v3选择的T5-base')
    result={'method':item.name,'selected':{'model':'t5_base'},
            'candidates':[{'model':m,'dev_fingerprint':total['models'][m]['fingerprint']} for m in model_keys() if m in total['models']],
            'baseline_dev_selection':sha256(ROOT/'configs/v3/primary_model.json'),
            'selection':'T5-base固定主线；其他模型仅补充；等级/消融全部报告，无测试选模和性能门槛'}
    path=ROOT/f'configs/{item.name}/primary_model.json'
    if write:
        if path.exists() and read_json(path)!=result and (ROOT/f'manifests/test_usage_{item.name}.json').exists():
            raise ValueError('测试已开始，不得改变开发身份或模型集合')
        write_json(path,result)
    return result


def enrich_report(base_report,model,cfg,data,split,cases,fixed,binding,ledger):
    from ..planning.verification import metrics
    item=method_for(cfg['method'])
    report=base_report(model,cfg,data,split,cases,fixed,binding,ledger)
    report['weight_lineage']={'source_training_method':item.source,'source_protocol':'v2',
                              'evaluation_baseline':'v3','V_training_fingerprint':binding.get('V'),
                              'training_policy':'inherit_v2_fixed_final','new_training_records':0}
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
    if item.family=='4level':
        report['state_tracking']={'level':item.key,'number':item.level,'title':item.title,
                                  'design':'cumulative_information','executor_used_in_model_prediction':False,
                                  'geometric_rule_facts_precomputed':item.level==4,'max_verify_source_tokens':2048}
        report['representation_lengths']={}
        for name,(_,selected) in panels.items():
            lengths=[c['self_verification']['detail']['input_tokens'] for c in selected if 'input_tokens' in c['self_verification']['detail']]
            report['representation_lengths'][name]={'count':len(selected),'accepted_with_token_count':len(lengths),
                'max_tokens':max(lengths,default=None),'mean_tokens':sum(lengths)/len(lengths) if lengths else None,
                'interface_failure_count':sum(c['self_verification']['prediction']['failure'] is not None for c in selected)}
    else:
        from ..verify_multitask.targets import coordinate_metrics
        report['multitask_model']={'representation':'raw_grid_numbered_actions','auxiliary_weight':cfg['auxiliary_weight'],
            'coordinate_source_in_prediction':'neural_heads','computed_state_in_input':False,
            'executor_used_in_model_prediction':False,'new_training_records':0,'decoder':'local_greedy'}
        report['auxiliary_coordinate_metrics']={name:coordinate_metrics(rows,selected) for name,(rows,selected) in panels.items()}
    return report


@contextmanager
def active(method):
    item=method_for(method)
    original_report=evaluation.report_for
    key=item.key if item.family=='4level' else 'format'
    changes=[(protocol,'render',lambda grid,candidate:render(grid,candidate,key)),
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
    item=method_for(method)
    if split not in SPLITS:raise ValueError('未知分区')
    if split!='dev':
        lock=ROOT/f'configs/{item.name}/primary_model.json'
        if not lock.exists() or read_json(lock)!=freeze_development(item.name,False):raise ValueError('先完成v3开发评价并冻结同一模型集合')
        if model not in {c['model'] for c in read_json(lock)['candidates']}:raise ValueError('模型不在开发冻结集合内')
    cfg,vcfg,binding,gpath,vpath=config.evaluation_binding(item.name,model,split)
    directory=evaluation.directory_for(item.name,model,split)
    if (directory/'binding.json').exists() and read_json(directory/'binding.json')!=binding:raise ValueError('不能复用不同来源的v3评价记录')
    write_json(directory/'binding.json',binding)
    if (directory/'summary.json').exists():return read_json(directory/'summary.json')
    if split!='dev':
        marker=ROOT/f'manifests/test_usage_{item.name}.json'
        value={'method':item.name,'dataset':sha256(MANIFEST),'dev_selection':sha256(ROOT/f'configs/{item.name}/primary_model.json')}
        if marker.exists() and read_json(marker)!=value:raise ValueError('测试开始后不能更改数据或开发冻结')
        write_json(marker,value)
    require_gpu(cfg)
    with config.budget(item.name,model,split) as resource,active(item.name):
        seed_everything(42);torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        gt=AutoTokenizer.from_pretrained(gpath,local_files_only=True)
        vt=AutoTokenizer.from_pretrained(vpath,local_files_only=True)
        gn=AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to('cuda').eval()
        if item.family=='4level':
            from ..planning.model import StepVerifier
            from ..planning.verification import Verifier
            vn=StepVerifier.from_pretrained(vpath,local_files_only=True).to('cuda').eval()
        else:
            from ..verify_multitask.model import MultitaskVerifier
            from ..verify_multitask.verification import Verifier
            vn=MultitaskVerifier.from_pretrained(vpath,local_files_only=True).to('cuda').eval()
        v=Verifier(vn,vt,vcfg,resource,directory/'verify_cache')
        g=Predictor(gn,gt,cfg,resource,directory/'generate_cache')
        data=load([split+'_'+key for key in ('generate','verify','repair_seeds','samples','records')])
        report=evaluation.evaluate_with_predictors(model,cfg,data,split,g,v,directory,binding)
        report['performance']={'seconds':time.perf_counter()-began,'actual_generate_calls':g.calls,'actual_verify_calls':v.calls,
            'cache_hits':g.hits+v.hits,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_policy':'reset_before_each_method_model_split'}
        write_json(directory/'summary.json',report)
    return report
