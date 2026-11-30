#!/usr/bin/env python3
"""创建独立复现目录，不复制已发表结果、权重、校准锁或历史成本。"""
import argparse,json,os,shutil
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())

def create(output):
 output=output.resolve()
 if output.exists() or output==ROOT or ROOT in output.parents:raise ValueError('使用仓库外尚不存在的目录')
 output.mkdir(parents=True)
 for name in ['src','scripts','tests','docs','configs','data']:
  shutil.copytree(ROOT/name,output/name,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 for name in ['README.md','plan.md','.gitignore','pyproject.toml','requirements.txt','requirements-lock.txt']:
  shutil.copy2(ROOT/name,output/name)
 (output/'manifests').mkdir()
 for name in ['models.json','flan_models.json','upstream_probe.json','runtime_aliases.json']:
  shutil.copy2(ROOT/'manifests'/name,output/'manifests'/name)
 for x in json.loads((ROOT/'manifests/runtime_aliases.json').read_text()):
  old=output/x['compatibility_path'];new=output/x['canonical_path']
  if old.exists() or old.is_symlink():continue
  if old.suffix:continue
  new.mkdir(parents=True,exist_ok=True);old.parent.mkdir(parents=True,exist_ok=True)
  old.symlink_to(os.path.relpath(new,old.parent),target_is_directory=True)
 (output/'manifests/gpu_budget_total.json').write_text(json.dumps({'schema_version':'gridpath.gpu_budget.v1','entries':[]})+'\n')
 print('独立运行目录创建完成；未训练、下载或复制已发表结果。')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();create(a.output)
