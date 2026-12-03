"""CPU检查v3数据、长度、训练来源与baseline v3 G；不运行神经模型。"""
import shutil
import time
from ..baseline_v3.data import ROOT,MANIFEST,audit,load
from ..baseline_v3 import config as baseline
from ..experiments.config import pretrained_card
from ..training_config import read_json,write_json,sha256
from ..data_schema import grid_from_record
from ..planning import protocol
from . import method_for
from . import config
from .runtime import active


def prepare(methods,models):
    from transformers import AutoTokenizer
    began=time.perf_counter();items=[method_for(m) for m in methods]
    if not items or len({m.family for m in items})!=1:raise ValueError('选择同一方法族')
    checked=audit();data=load();entries=read_json(config.LEDGER)['entries']
    hours=sum(e.get('wall_seconds',0) for e in entries)/3600
    if any(e['status']=='running' for e in entries) or hours>=20:raise ValueError('先结账GPU会话并检查累计预算，不清空历史')
    primary=read_json(ROOT/'configs/v3/primary_model.json')
    if primary['selected']['model']!='t5_base':raise ValueError('Part 2主线必须预先固定为baseline v3的T5-base')
    result={'status':'passed','family':items[0].family,'gpu_calls':0,'data':checked,
            'requested_models':list(models),'methods':{},'gpu_hours_used':hours,'gpu_hours_remaining':20-hours,
            'dataset_sha256':sha256(MANIFEST),'baseline_G_source':baseline.weight_source()}
    tokenizers={};missing=[]
    for model in models:
        _,gpath,gb=baseline.completed_model('v3',model,'generate')
        report=read_json(ROOT/f'results/v3/{model}/dev/summary.json')
        if (report['method'],report['model'],report['split'])!=('v3',model,'dev'):raise ValueError('先完成所选模型baseline v3开发评价')
        tokenizers[model]=(AutoTokenizer.from_pretrained(gpath,local_files_only=True),gb)
    for item in items:
        result['methods'][item.name]={}
        for model in models:
            cfg=config.config_for(item.name,model);tok,gb=tokenizers[model]
            source_path=ROOT/cfg['run_directory']
            source={'source_training_method':item.source,'source_checkpoint_directory':str(source_path.relative_to(ROOT))}
            if (source_path/'completed.json').exists():
                _,path,vb=config.completed_model(item.name,model)
                source.update(status='reuse_complete',training_fingerprint=vb['fingerprint'],checkpoint=str(path.relative_to(ROOT)),new_training_updates=0)
            else:
                pretrained_card(model,cfg,True)
                missing.append((item.name,model))
                source.update(status='needs_training',maximum_total_V_updates=750,maximum_total_V_exposures=3000)
            lengths={};groups={'train_V1000':data['train_verify']}
            groups.update({s+'_C140':data[s+'_verify'] for s in ('dev','test_id','test_ood')})
            with active(item.name):
                for key,rows in groups.items():
                    features=[protocol.feature(tok,grid_from_record(r),r['candidate_plan'],cfg['verify_source_tokens']) for r in rows]
                    counts=[len(f['input_ids']) for f in features]
                    lengths[key]={'count':len(rows),'max_tokens':max(counts),'mean_tokens':sum(counts)/len(counts)}
            # 相同记录内的辅助标签只作离线审计，不交给无标签预测feature。
            if item.family=='multitask':
                from ..coordinate_verifier.targets import coordinate_targets
                for rows in groups.values():
                    for row in rows:coordinate_targets(grid_from_record(row),row['candidate_plan'],row['trace_labels'])
            result['methods'][item.name][model]={'weights':source,'lengths':lengths,'baseline_G':gb['fingerprint'],
                'V_source_records':1000,'source_V_max_epochs':3,'representation':item.key if item.family=='4level' else 'format',
                'auxiliary_weight':cfg.get('auxiliary_weight'),'new_generator_training':False}
    # 已完成来源不复制权重。缺失模型的训练额外空间为估计的编码器/头与原子快照。
    params={'t5_base':109657750,'t5_small':35350278,'flan_t5_base':109657750,'flan_t5_small':35352278}
    reserve=1_000_000_000+(sum(params[m] for _,m in missing)+max((params[m] for _,m in missing),default=0))*12
    free=shutil.disk_usage(ROOT).free
    if free<reserve:raise ValueError(f'需要约{reserve/1e9:.2f}GB空间；已完成权重只引用，不复制')
    result.update(storage_reserve_bytes=reserve,free_bytes=free,cpu_wall_seconds=time.perf_counter()-began,
                  missing_training_sources=[{'method':m,'model':k} for m,k in missing])
    path=ROOT/('results/verify_4level_v3' if items[0].family=='4level' else 'results/improvement_verify_multitask_v3')
    write_json(path/'preparation.json',result)
    return result
