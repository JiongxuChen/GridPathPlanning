#!/usr/bin/env python3
"""v3主线统一入口：固定共享训练后端，评价只采用G60+C140。"""
import argparse,subprocess
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
MODELS=('t5_base','t5_small','flan_t5_base','flan_t5_small')

def commands(mode,models,split='dev'):
    if not models or any(m not in MODELS for m in models) or len(set(models))!=len(models):
        raise ValueError('模型集合必须非空、有效且不重复')
    prefix=['bash','scripts/internal/run_phase4_v3.sh']
    if mode=='resources':return [['bash','scripts/internal/run_phase4_v1.sh','prepare',m] for m in models]
    if mode=='prepare':return [['bash','scripts/internal/run_phase4_v2.sh','prepare',*models],prefix+['prepare','--models',*models]]
    if mode=='train':return [['bash','scripts/internal/run_phase4_v2.sh','train',*models],prefix+['weights','--source','v2','--models',*models]]
    if mode in ('evaluate','test'):return [prefix+[mode,'--models',*models]]
    if mode=='review':return [prefix+[mode,'--split',split,'--models',*models]]
    raise ValueError('未知操作')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('resources','prepare','train','evaluate','test','review'))
    p.add_argument('--models',nargs='+',choices=('all',*MODELS),default=['all'])
    p.add_argument('--split',choices=('dev','test_id','test_ood'),default='dev')
    a=p.parse_args()
    if ('all' in a.models and len(a.models)!=1) or len(set(a.models))!=len(a.models):p.error('all不可混用，模型不可重复')
    if a.split!='dev' and a.mode!='review':p.error('--split只用于review；test自动覆盖两个测试面板')
    models=list(MODELS) if a.models==['all'] else a.models
    for command in commands(a.mode,models,a.split):
        print('执行：'+' '.join(command),flush=True)
        subprocess.run(command,cwd=ROOT,check=True)

if __name__=='__main__':main()
