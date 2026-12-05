"""v3独立入口：四模型、G60+C140、C-invalid80共用四路修复。"""
import argparse
import json
from baseline.common.training_config import model_keys
from baseline.data import SPLITS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','weights','pilot','train','evaluate','test','summarize','select','review'))
    parser.add_argument('--models',nargs='+',choices=('all',*model_keys()),default=['all'])
    parser.add_argument('--source',choices=('fresh',),default='fresh',help='仅weights使用；当前v3独立初始化')
    parser.add_argument('--split',choices=SPLITS)
    args=parser.parse_args()
    if len(set(args.models))!=len(args.models) or ('all' in args.models and len(args.models)>1):parser.error('模型不可重复，all不能混用')
    models=list(model_keys()) if args.models==['all'] else args.models
    if args.mode in ('prepare','weights','train','pilot','evaluate','select') and args.split not in (None,'dev'):parser.error('准备、训练和开发选模不读取测试')
    if args.mode=='test' and args.split=='dev':parser.error('test仅允许test_id/test_ood')
    if args.mode=='prepare':
        from baseline.preparation import prepare
        print(json.dumps(prepare('v3',models),ensure_ascii=False,indent=2));return
    if args.mode=='weights':
        from baseline.config import set_weight_source
        print(json.dumps(set_weight_source(args.source,models),ensure_ascii=False,indent=2));return
    if args.mode in ('train','pilot'):
        from baseline.training import run
        for model in models:
            for role in ('generate','verify'):
                result=run('v3',model,role,True)
                if result.get('status')=='stopped':raise SystemExit(130)
                if args.mode=='train':result=run('v3',model,role)
                print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
                if result.get('status')=='stopped':raise SystemExit(130)
        return
    from baseline import evaluation as e
    splits=[args.split] if args.split else ['test_id','test_ood'] if args.mode=='test' else ['dev']
    for split in splits:
        if args.mode in ('evaluate','test'):
            for model in models:
                result=e.run('v3',model,split)
                print(json.dumps({k:result[k] for k in ('method','model','split','record_budget')},ensure_ascii=False),flush=True)
        if args.mode in ('evaluate','test','summarize'):
            e.summarize_files('v3',split,models)
        if (args.mode in ('evaluate','summarize') and split=='dev') or args.mode=='select':
            print(e.select_primary('v3',models=models),flush=True)
        if args.mode in ('evaluate','test','review'):
            print(e.review('v3',split,models),flush=True)
