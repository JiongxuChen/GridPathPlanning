#!/usr/bin/env python3
"""无需权重、无需GPU：核验公开压缩证据及全部原始/修复路径离线评分。"""
import argparse,gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
from gridpath.data_schema import grid_from_record
from gridpath.inference import Prediction,score_path
from gridpath.executor import execute
from gridpath.metrics import aggregate_verification_metrics
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())

def main():
 p=argparse.ArgumentParser();p.add_argument('--methods',nargs='+');p.add_argument('--include-archive',action='store_true');a=p.parse_args()
 versions={}
 for version in ['v1','v2','v3']:
  rows={}
  for file in (ROOT/'data'/version).rglob('*.jsonl'):
   for line in file.read_text().splitlines():
    r=json.loads(line)
    if 'sample_id' in r:rows[r['sample_id']]=r
  versions[version]=rows
 archives=json.loads((ROOT/'manifests/result_archives.json').read_text())['archives']
 count=paths=verification_records=0
 for item in archives:
  method=item['path'].split('/')[1]
  if a.methods and method not in a.methods:continue
  if not a.methods and not a.include_archive and (method in ('v1','v2') or method.endswith('_v2')):continue
  file=ROOT/item['path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256'],item['path']
  version='v1' if method=='v1' else 'v2' if method=='v2' or method.endswith('_v2') else 'v3'
  rows=versions[version];n=0;truths=[];predictions=[]
  with gzip.open(file,'rt') as stream:
   for line in stream:
    c=json.loads(line);n+=1;row=rows[c['sample_id']]
    if 'initial' not in c:
     truth=execute(grid_from_record(row),row['candidate_plan']).verification_label
     assert truth==c['executor_feedback'],(method,c['sample_id'],'verification truth')
     truths.append(truth);predictions.append(c['self_verification']['effective_label']);verification_records+=1
     continue
    initial,scoring=score_path(row,Prediction(**c['initial']),72)
    assert initial.success==c['initial_success'],(method,c['sample_id'],'initial')
    assert json.loads(json.dumps(scoring['execution']))==c['initial_scoring']['execution'],(method,c['sample_id'],'initial trace')
    paths+=1
    for route,o in c['outcomes'].items():
     result,scoring=score_path(row,Prediction(**o['prediction']),72)
     assert result.success==o['success'] and result.feasible==o['feasible'],(method,c['sample_id'],route)
     assert json.loads(json.dumps(scoring['execution']))==o['scoring']['execution'],(method,c['sample_id'],route,'trace')
     paths+=1
  assert n==item['records'];count+=n
  if truths:
   summary=json.loads((file.parent/'summary.json').read_text());metrics=aggregate_verification_metrics(truths,predictions)
   for key in ['classification_accuracy','macro_f1','first_error_localization_accuracy','error_type_accuracy','joint_diagnosis_accuracy']:
    assert metrics[key]==summary['fixed_verification']['self'][key],(method,key)
 print(json.dumps({'status':'passed','records_checked':count,'path_scores_replayed':paths,'verification_records_replayed':verification_records,'gpu_calls':0,'scope':'核对压缩证据哈希和执行评分；不重新运行神经网络或声称验证训练来源。'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
