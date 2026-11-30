"""五种配置的独立准备、CPU比较与可复现命令入口。"""
import argparse
import csv
import io
import json
import shutil
import time
from collections import Counter
from ..baseline_v3.data import ROOT, SPLITS, load, audit
from ..baseline_v3 import evaluation
from ..training_config import model_keys, read_json, write_json, sha256
from ..data_schema import grid_from_record
from ..verify_v3 import method_for
from ..verify_v3 import config as inherited_config, runtime as inherited_runtime
from ..verify_v3.reporting import verify_pair
from . import config, runtime

LEVELS = ('format','state','relation','rule_facts','relation_set')


def name(level):
    return config.METHOD if level=='relation_set' else method_for(level).name


def prepare(levels, models):
    from transformers import AutoTokenizer
    from .model import feature
    began = time.perf_counter()
    checked = audit()
    data = load(['train_verify']+[s+'_verify' for s in SPLITS])
    entries = read_json(config.LEDGER)['entries']
    hours = sum(e.get('wall_seconds',0) for e in entries)/3600
    if hours>=20 or any(e['status']=='running' for e in entries):
        raise ValueError('先核查共享GPU账本，不能覆盖未结束会话')
    if read_json(ROOT/'configs/v3/primary_model.json')['selected']['model']!='t5_base':
        raise ValueError('主线固定为baseline v3选定的T5-base')
    output = dict(status='passed', study=config.STUDY, gpu_calls=0, data=checked,
                   gpu_hours_used=hours, gpu_hours_remaining=20-hours, methods={}, missing_training_sources=[])
    reserve = 1_000_000_000
    for level in levels:
        method = name(level)
        output['methods'][method] = {}
        for model in models:
            if level!='relation_set':
                cfg = inherited_config.config_for(method,model)
                try:
                    _, path, identity = inherited_config.completed_model(method,model)
                    value = dict(status='reuse_complete', checkpoint=str(path.relative_to(ROOT)),
                                 fingerprint=identity['fingerprint'], new_training_updates=0)
                except FileNotFoundError:
                    value = dict(status='needs_training', maximum_total_updates=750)
                    output['missing_training_sources'].append(dict(level=level,model=model))
                    reserve += 4_000_000_000
            else:
                cfg, train, dev, identity = config.binding_for(method,model,verify_weights=True)
                if len(train)!=1000 or len(dev)!=140 or Counter(r['is_valid'] for r in train)!={True:500,False:500}:
                    raise ValueError('必须保持V1000原始记录和C140开发评价')
                tokenizer = AutoTokenizer.from_pretrained(ROOT/cfg['model_directory'],local_files_only=True)
                lengths = {}
                for key, rows in data.items():
                    features = [feature(tokenizer,grid_from_record(r),r['candidate_plan'],cfg['verify_source_tokens']) for r in rows]
                    counts = [len(f['input_ids']) for f in features]
                    lengths[key] = dict(count=len(counts),max_tokens=max(counts),
                                        max_obstacles=max(len(r['obstacles']) for r in rows))
                directory = ROOT/cfg['run_directory']
                value = dict(status='needs_training', maximum_total_updates=750, lengths=lengths,
                             training_fingerprint=identity['fingerprint'])
                if (directory/'completed.json').exists():
                    _, path, _ = config.completed_model(method,model)
                    value.update(status='reuse_complete',checkpoint=str(path.relative_to(ROOT)),new_training_updates=0)
                else:
                    reserve += 4_000_000_000
                    output['missing_training_sources'].append(dict(level=level,model=model))
            output['methods'][method][model] = value
    free = shutil.disk_usage(ROOT).free
    if free<reserve:
        raise ValueError(f'预计需预留{reserve/1e9:.1f}GB，当前可用{free/1e9:.1f}GB')
    output.update(storage_reserve_bytes=reserve,free_bytes=free,cpu_wall_seconds=time.perf_counter()-began)
    write_json(ROOT/f'results/{config.STUDY}/preparation.json',output)
    return output


def compare(levels, models, split):
    reports = {}
    for method in ['v3']+[name(level) for level in levels]:
        reports[method] = {}
        for model in models:
            directory = ROOT/f'results/{method}/{model}/{split}'
            r = read_json(directory/'summary.json')
            if (r['method'],r['model'],r['split'])!=(method,model,split):
                raise ValueError('比较身份不一致')
            if r['panel_sizes']['fixed_verification']!=140 or r['panel_sizes']['controlled_repair_candidates']!=80:
                raise ValueError('只比较v3的C140／invalid80协议')
            if method!='v3':
                verify_pair(ROOT/f'results/v3/{model}/{split}',directory)
            reports[method][model] = r
    result = dict(study=config.STUDY,split=split,requested_models=models,levels=levels,reports=reports,
                  same_G_and_executor_outputs=True, calibrated=False,
                  design='四档累积信息＋第三级关系分支的集合融合扩展；不按测试选方法',
                  test_status='开发评价' if split=='dev' else '已使用测试集上的配对评价，非新盲测')
    directory = ROOT/f'results/{config.STUDY}'
    write_json(directory/f'comparison_{split}.json',result)
    paths, verification = [], []
    for method, group in reports.items():
        for model, r in group.items():
            prefix = dict(method=method,model=model)
            for panel, body in r['panels'].items():
                paths.append({**prefix,'panel':panel,'verifier':'offline_scoring','repair':'direct',**body['direct']})
                for verifier, route in body['feedback_routes'].items():
                    for repair, scores in route['repairs'].items():
                        paths.append({**prefix,'panel':panel,'verifier':verifier,'repair':repair,**scores})
                for verifier, scores in body['verification'].items():
                    verification.append({**prefix,'panel':panel,'verifier':verifier,**scores})
            for panel, key in [('fixed_C140','fixed_verification'),('all_candidates','verification_all_candidates')]:
                for verifier, scores in r[key].items():
                    verification.append({**prefix,'panel':panel,'verifier':verifier,**scores})
    for label, rows in [('metrics',paths),('verification',verification)]:
        columns = ['method','model','panel','verifier']+(['repair'] if label=='metrics' else [])
        columns += sorted({k for row in rows for k,v in row.items() if k not in columns and not isinstance(v,(dict,list))})
        stream = io.StringIO()
        writer = csv.DictWriter(stream,columns,extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:v for k,v in row.items() if k in columns})
        (directory/f'comparison_{label}_{split}.csv').write_text(stream.getvalue())
    return {k:v for k,v in result.items() if k!='reports'}


def main():
    parser = argparse.ArgumentParser(description='五种验证配置：关系辅助＋集合融合，原始argmax，无新增数据')
    parser.add_argument('mode',choices=('prepare','pilot','train','evaluate','test','summarize','review','compare'))
    parser.add_argument('--models',nargs='+',choices=('all',*model_keys()),default=['t5_base'])
    parser.add_argument('--levels',nargs='+',choices=('all',*LEVELS),default=['all'])
    parser.add_argument('--split',choices=SPLITS)
    args = parser.parse_args()
    def expand(values, choices):
        if len(set(values))!=len(values) or ('all' in values and len(values)>1):
            parser.error('选项不能重复，all不能混用')
        return list(choices) if values==['all'] else values
    models, levels = expand(args.models,model_keys()), expand(args.levels,LEVELS)
    if args.mode in ('prepare','pilot','train','evaluate') and args.split not in (None,'dev'):
        parser.error('准备／训练／开发评价不能传入测试分区')
    if args.mode=='test' and args.split=='dev':
        parser.error('test不能接受dev')
    if args.mode=='prepare':
        print(json.dumps(prepare(levels,models),ensure_ascii=False,indent=2));return
    if args.mode in ('pilot','train'):
        for level in levels:
            for model in models:
                invoke = ((lambda pilot:runtime.train(model,pilot)) if level=='relation_set' else
                          (lambda pilot:inherited_config.train(name(level),model,pilot)))
                result = invoke(True)
                if result.get('status')=='stopped':raise SystemExit(130)
                if args.mode=='train':result=invoke(False)
                print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
                if result.get('status')=='stopped':raise SystemExit(130)
        return
    splits = [args.split] if args.split else ['test_id','test_ood'] if args.mode=='test' else ['dev']
    for split in splits:
        for level in levels:
            method = name(level)
            if split=='dev' and args.mode in ('evaluate','summarize') and (ROOT/f'manifests/test_usage_{method}.json').exists():
                frozen = read_json(ROOT/f'configs/{method}/primary_model.json')
                if set(models)!={c['model'] for c in frozen['candidates']}:
                    raise ValueError('测试开始后不得改变开发模型集合；补充模型请在独立复现目录运行')
            if args.mode in ('evaluate','test'):
                for model in models:
                    if level=='relation_set':runtime.run(model,split)
                    else:inherited_runtime.run(method,model,split)
            scope = runtime.active() if level=='relation_set' else inherited_runtime.active(method)
            with scope:
                if args.mode in ('evaluate','test','summarize'):
                    evaluation.summarize_files(method,split,models)
                    if split=='dev':
                        freeze = runtime.freeze_development if level=='relation_set' else inherited_runtime.freeze_development
                        freeze(method,models=models)
                if args.mode in ('evaluate','test','review'):
                    print(evaluation.review(method,split,models),flush=True)
        if args.mode in ('evaluate','test','compare'):
            print(json.dumps(compare(levels,models,split),ensure_ascii=False,indent=2),flush=True)
