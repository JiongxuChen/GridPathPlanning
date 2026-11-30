"""冻结多任务网络：开发集四偏置校准、零偏置消融及完整v3评价。"""
import argparse
import json
from ..training_config import model_keys,read_json
from ..baseline_v3.data import ROOT
from ..baseline_v3 import evaluation
from . import VARIANTS,method_for
from . import config,runtime,reporting


def main():
    keys=list(VARIANTS)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','calibrate','evaluate','test','summarize','review','compare'))
    parser.add_argument('--models',nargs='+',choices=('all',*model_keys()),default=['t5_base'])
    parser.add_argument('--variants',nargs='+',choices=keys,default=keys)
    parser.add_argument('--split',choices=('dev','test_id','test_ood'))
    args=parser.parse_args()
    def expand(values,choices):
        if len(set(values))!=len(values) or ('all' in values and len(values)>1):parser.error('选项不能重复，all不能混用')
        return list(choices) if values==['all'] else values
    models=expand(args.models,model_keys())
    selected=expand(args.variants,keys)
    methods=[method_for(key) for key in selected]
    if args.mode in ('prepare','calibrate','evaluate') and args.split not in (None,'dev'):parser.error('准备/校准/开发评价不接受测试分区')
    if args.mode=='test' and args.split=='dev':parser.error('test只接受test_id/test_ood')
    if args.mode=='prepare':
        from .preparation import prepare
        print(json.dumps(prepare(methods,models),ensure_ascii=False,indent=2));return
    if args.mode=='calibrate':
        for method in methods:
            for model in models:
                print(json.dumps(config.fit_calibration(method,model),ensure_ascii=False,indent=2),flush=True)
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
