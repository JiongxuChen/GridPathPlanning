"""CPU数据、来源、长度、预算审计；不初始化或运行预训练神经网络。"""
import shutil,time
from ..baseline_v3.data import ROOT,MANIFEST,audit,load,SPLITS
from ..training_config import read_json,write_json,sha256
from ..data_schema import grid_from_record
from . import METHOD,method_for
from . import config
from .features import feature


def source_integrity():
    """核对既有训练/评价绑定中全部源码，缓存哈希避免重复读取。"""
    files=list((ROOT/'checkpoints').glob('*/*/*/run.json'))+list((ROOT/'results').glob('*/*/*/binding.json'))
    checked={};bindings=0
    for path in files:
        if METHOD in str(path) or 'multitask_tracker_no_coordinate_v3' in str(path):continue
        value=read_json(path);sources=value.get('sources',{})
        if not sources:continue
        bindings+=1
        for key,expected in sources.items():
            if key not in checked:checked[key]=sha256(ROOT/key)
            if checked[key]!=expected:raise ValueError('既有来源改变：'+key+'；绑定：'+str(path.relative_to(ROOT)))
    return {'status':'passed','bindings':bindings,'unique_source_paths':len(checked)}


def prepare(methods,models):
    from transformers import AutoTokenizer
    began=time.perf_counter();checked=audit();entries=read_json(config.LEDGER)['entries']
    hours=sum(e.get('wall_seconds',0) for e in entries)/3600
    if any(e['status']=='running' for e in entries) or hours>=20:raise ValueError('请先核对GPU会话和预算，不清空历史')
    if read_json(ROOT/'configs/v3/primary_model.json')['selected']['model']!='t5_base':raise ValueError('Part2主线固定T5-base')
    result={'status':'passed','gpu_calls':0,'methods':{},'requested_models':list(models),'data':checked,
            'existing_source_integrity':source_integrity(),'dataset_sha256':sha256(MANIFEST),
            'gpu_hours_used':hours,'gpu_hours_remaining':20-hours}
    missing=[]
    for model in models:
        cfg=config.config_for(methods[0],model);config.baseline.pretrained_card(model,cfg,True)
        tok=AutoTokenizer.from_pretrained(ROOT/cfg['model_directory'],local_files_only=True)
        data=load(['train_verify']+[s+'_verify' for s in SPLITS]);dev,sources=config.dev_rows(model)
        if len(dev)!=200 or len(sources)!=60:raise ValueError('开发必须C140+同G60派生验证')
        lengths={};totals={'positions':0,'obstacle_positive':0,'boundary_positive':0}
        for panel,rows in {**data,'dev_with_G60':dev}.items():
            counts=[]
            for row in rows:
                grid=grid_from_record(row)
                plain=feature(tok,grid,row['candidate_plan'],cfg['verify_source_tokens'])
                labeled=feature(tok,grid,row['candidate_plan'],cfg['verify_source_tokens'],row['trace_labels'])
                if any(plain[k]!=labeled[k] for k in plain):raise ValueError('标签污染了预测输入')
                counts.append(len(plain['input_ids']))
                if panel=='train_verify':
                    totals['positions']+=sum(v!=-100 for v in labeled['boundary_labels'])
                    totals['obstacle_positive']+=sum(v==1 for r in labeled['obstacle_labels'] for v in r)
                    totals['boundary_positive']+=labeled['boundary_labels'].count(1)
            lengths[panel]={'count':len(rows),'max_tokens':max(counts),'mean_tokens':sum(counts)/len(counts)}
        if len(data['train_verify'])!=1000 or totals['obstacle_positive']!=125 or totals['boundary_positive']!=125:
            raise ValueError('固定V1000各125首错及空间监督配额不一致')
        for method in methods:
            cfg,_,_,binding=config.binding_for(method,model)
            run=ROOT/cfg['run_directory'];complete=(run/'completed.json').exists()
            if complete:config.completed_model(method,model)
            else:missing.append(model)
            result['methods'].setdefault(method_for(method),{})[model]={
                'status':'reuse_complete' if complete else 'needs_fresh_training',
                'training_fingerprint':binding['fingerprint'],'max_updates':750,'max_record_exposures':3000,
                'V_records':1000,'total_G_plus_V_records':4000,'max_epochs':3,
                'auxiliary_weight':cfg['auxiliary_weight'],'lengths':lengths,'spatial_targets':totals,
                'checkpoint_directory':cfg['run_directory'],'baseline_G':binding['baseline_G']['fingerprint']}
    params={'t5_base':110_000_000,'flan_t5_base':110_000_000,'t5_small':36_000_000,'flan_t5_small':36_000_000}
    reserve=1_000_000_000+(sum(params[m] for m in missing)+max((params[m] for m in missing),default=0))*12
    free=shutil.disk_usage(ROOT).free
    if free<reserve:raise ValueError(f'新实验需预留约{reserve/1e9:.2f}GB，可用{free/1e9:.2f}GB')
    result.update(storage_reserve_bytes=reserve,free_bytes=free,cpu_wall_seconds=time.perf_counter()-began)
    write_json(ROOT/f'results/{METHOD}/preparation.json',result)
    return result
