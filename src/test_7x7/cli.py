"""7×7测试入口；没有训练、校准拟合或模型选择命令。"""
import argparse
import json
from pathlib import Path
from baseline.common.training_config import ROOT,model_keys,write_json,read_json,sha256
from test_7x7.data import SPLITS,recipe,audit,load
from test_7x7.verifier import GEOMETRIES,feature
from improve_verify.pathwise_study import VARIANTS
from improve_repair.iterative_repair import VARIANTS as REPAIR
from test_7x7 import config,runtime,reporting


def prepare(models,improvement_models,geometry):
    report=audit();sources=config.sources()
    from transformers import AutoTokenizer
    for model in models:
        weights={}
        for role in ('generate','verify'):
            cfg,path,identity=config.model_source(model,role);weights[role]=identity
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
            lengths=[]
            for split in SPLITS:
                data=load(split);rows=data[split+('_generate' if role=='generate' else '_verify')]
                lengths += [len(tok(r['input_text'],truncation=False)['input_ids']) for r in rows]
            weights[role]['input_token_audit']={'max':max(lengths),'limit':cfg['max_source_tokens'],'over_limit':sum(n>cfg['max_source_tokens'] for n in lengths),
                                               'policy':'超长时计接口失败，不裁剪、不重采样'}
        value={'model':model,'weights':weights,'sources':sources,'recipe':recipe(),'new_training_updates':0}
        config.frozen(ROOT/f'manifests/test_7x7/prepared/baseline/{model}.json',value)
    for model in improvement_models:
        if model not in models:raise ValueError('improvement模型必须包括在本次baseline模型集合内')
        weights={}
        for network in ('tracker','no_tracker'):
            cfg,path,identity=config.model_source(model,network)
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
            lengths=[]
            for split in SPLITS:
                for r in load(split)[split+'_verify']:
                    from baseline.common.data_schema import grid_from_record
                    f=feature(tok,grid_from_record(r),r['candidate_plan'],10**9);lengths.append(len(f['input_ids']))
            biases,calibration=config.calibration_for(model,network)
            weights[network]={'identity':identity,'calibration':calibration,'biases':biases,'input_token_audit':{'max':max(lengths),
                'limit':cfg['verify_source_tokens'],'over_limit':sum(n>cfg['verify_source_tokens'] for n in lengths)}}
        value={'model':model,'weights':weights,'sources':sources,'recipe':recipe(),'geometry':geometry,'new_training_updates':0,'new_calibration_records':0}
        config.frozen(ROOT/f'manifests/test_7x7/prepared/improvement/{geometry}/{model}.json',value)
    return {'status':'prepared','dataset':report,'baseline_models':models,'improvement_models':improvement_models,'geometry':geometry,'gpu_calls':0}

def require_prepared(models,improvement_models,geometry):
    for stage,selected in [('baseline',models),('improvement',improvement_models)]:
        for m in selected:
            path=ROOT/f'manifests/test_7x7/prepared/{stage}'
            if stage=='improvement':path=path/geometry
            value=read_json(path/(m+'.json'))
            if value['sources']!=config.sources() or value['recipe']!=recipe():raise ValueError('来源变化，请先重新核对prepare，不能混用测试缓存')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','baseline','verify','repair','all','summarize','review','refresh_metrics'])
    p.add_argument('--models',nargs='+',choices=['all',*model_keys()],default=['all'])
    p.add_argument('--improvement-models',nargs='*',choices=model_keys(),default=None)
    p.add_argument('--split',nargs='+',choices=SPLITS,default=list(SPLITS))
    p.add_argument('--geometry',choices=GEOMETRIES,default='size_aware')
    p.add_argument('--repair-variants',nargs='+',choices=list(REPAIR),default=list(REPAIR))
    p.add_argument('--device',default='cuda:0');p.add_argument('--min-free-gib',type=float,default=4.)
    args=p.parse_args()
    if len(set(args.models))!=len(args.models) or ('all' in args.models and len(args.models)>1):p.error('--models不能重复或将all与其他模型混用')
    for name in ['split','repair_variants']:
        if len(set(getattr(args,name)))!=len(getattr(args,name)):p.error(name+'不能重复')
    if args.min_free_gib<=0:p.error('--min-free-gib必须为正')
    models=list(model_keys()) if args.models==['all'] else args.models
    if args.improvement_models is None:args.improvement_models=['t5_base'] if 't5_base' in models else []
    if len(set(args.improvement_models))!=len(args.improvement_models):p.error('--improvement-models不能重复')
    if args.mode in ('verify','repair','all') and not args.improvement_models:p.error('该模式需指定有冻结改进权重的--improvement-models')
    if not set(args.improvement_models)<=set(models):p.error('--models必须包含--improvement-models的模型')
    if args.mode=='prepare':print(json.dumps(prepare(models,args.improvement_models,args.geometry),ensure_ascii=False,indent=2));return
    if args.mode=='summarize':print(json.dumps(reporting.summarize(models,args.improvement_models,args.split,args.geometry,args.repair_variants),ensure_ascii=False,indent=2));return
    if args.mode=='refresh_metrics':
        from test_7x7.maintenance import refresh_metrics
        print(json.dumps(refresh_metrics(args.improvement_models,args.split,args.geometry),ensure_ascii=False,indent=2));return
    require_prepared(models,args.improvement_models if args.mode in ('verify','repair','all','review') else [],args.geometry)
    if args.mode in ('baseline','all'):
        for m in models:
            for s in args.split:
                runtime.baseline(m,s,args.device,args.min_free_gib)
                print(runtime.review('baseline',m,s),flush=True)
    if args.mode in ('verify','all'):
        for m in args.improvement_models:
            for s in args.split:
                runtime.verify(m,s,args.geometry,args.device,args.min_free_gib)
                for v in VARIANTS:print(runtime.review('verify',m,s,args.geometry,v),flush=True)
    if args.mode in ('repair','all'):
        for m in args.improvement_models:
            for s in args.split:
                for v in args.repair_variants:
                    runtime.repair(m,s,v,args.geometry,args.device,args.min_free_gib)
                    print(runtime.review('repair',m,s,args.geometry,v),flush=True)
    if args.mode=='review':
        for m in models:
            for s in args.split:print(runtime.review('baseline',m,s),flush=True)
        for m in args.improvement_models:
            for s in args.split:
                for v in VARIANTS:print(runtime.review('verify',m,s,args.geometry,v),flush=True)
                for v in args.repair_variants:print(runtime.review('repair',m,s,args.geometry,v),flush=True)
    print(json.dumps(reporting.summarize(models,args.improvement_models,args.split,args.geometry,args.repair_variants),ensure_ascii=False,indent=2))
