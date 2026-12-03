"""统一v3入口：继承方法权重，独立C140/R80评价与配对比较。"""
import argparse
import json
from ..training_config import model_keys,read_json
from ..baseline_v3.data import ROOT
from ..baseline_v3 import evaluation
from . import family_methods,method_for
from . import config,runtime,reporting


def main(family):
    options=family_methods(family);keys=[m.key for m in options]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','pilot','train','evaluate','test','summarize','review','compare'))
    parser.add_argument('--models',nargs='+',choices=('all',*model_keys()),default=['t5_base'])
    if family=='4level':parser.add_argument('--levels',nargs='+',choices=('all',*keys),default=['all'])
    else:parser.add_argument('--variants',nargs='+',choices=keys,default=keys)
    parser.add_argument('--split',choices=('dev','test_id','test_ood'))
    args=parser.parse_args()
    def expand(values,choices):
        if len(set(values))!=len(values) or ('all' in values and len(values)>1):parser.error('选项不能重复，all不能混用')
        return list(choices) if values==['all'] else values
    models=expand(args.models,model_keys())
    selected=expand(args.levels if family=='4level' else args.variants,keys)
    methods=[method_for(key).name for key in selected]
    if args.mode in ('prepare','pilot','train','evaluate') and args.split not in (None,'dev'):parser.error('准备/训练/开发评价不接受测试分区')
    if args.mode=='test' and args.split=='dev':parser.error('test只接受test_id/test_ood')
    if args.mode=='prepare':
        from .preparation import prepare
        print(json.dumps(prepare(methods,models),ensure_ascii=False,indent=2));return
    if args.mode in ('pilot','train'):
        for method in methods:
            for model in models:
                print(f'{method}/{model}: 当前v3独立训练，已完成权重只读复用',flush=True)
                result=config.train(method,model,pilot=True)
                if result.get('status')=='stopped':raise SystemExit(130)
                if args.mode=='train':result=config.train(method,model)
                print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
                if result.get('status')=='stopped':raise SystemExit(130)
        return
    splits=[args.split] if args.split else ['test_id','test_ood'] if args.mode=='test' else ['dev']
    for split in splits:
        if args.mode!='compare':
            for method in methods:
                marker=ROOT/f'manifests/test_usage_{method}.json'
                if split=='dev' and args.mode in ('evaluate','summarize') and marker.exists():
                    frozen=read_json(ROOT/f'configs/{method}/primary_model.json')
                    if set(models)!={c['model'] for c in frozen['candidates']}:raise ValueError('测试开始后不得改变开发模型集合')
                if args.mode in ('evaluate','test'):
                    for model in models:
                        print(f'{method}/{model}/{split}',flush=True)
                        runtime.run(method,model,split)
                with runtime.active(method):
                    if args.mode in ('evaluate','test','summarize'):evaluation.summarize_files(method,split,models)
                    if split=='dev' and args.mode in ('evaluate','summarize'):runtime.freeze_development(method,models=models)
                    if args.mode in ('evaluate','test','review'):print(evaluation.review(method,split,models),flush=True)
        if args.mode in ('evaluate','test','compare'):
            print(json.dumps(reporting.compare(methods,models,split),ensure_ascii=False,indent=2),flush=True)
