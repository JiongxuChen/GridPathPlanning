#!/usr/bin/env python3
"""无需权重、无需GPU：核验公开压缩证据及全部原始/修复路径离线评分。"""
import argparse,gzip,hashlib,json,sys,math
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
from baseline.common.data_schema import grid_from_record
from baseline.common.inference import Prediction,score_path
from baseline.common.executor import execute
from baseline.common.metrics import aggregate_verification_metrics
from baseline.planning.protocol import aggregate, actions_of
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())


def replay_iterative(row,saved):
 from improve_repair.iterative_repair.experiment import build_case
 pending=[];verification_queue=[]
 for route in saved['routes'].values():
  for rnd in route['rounds']:
   pool=[route['candidates'][i] for i in rnd['candidate_indices']]
   if rnd['request']:
    prefix=rnd['detail']['prefix']
    suffix=[Prediction(' '.join(c['prediction']['text'].split()[len(prefix):]),c['prediction']['generated_tokens'],c['prediction']['failure']) for c in pool]
    pending.append((rnd['request'],suffix))
   verification_queue.extend(c for c in pool if c['prediction']['failure'] is None)
 def predict(prompt,**kwargs):
  request,values=pending.pop(0)
  assert prompt==request['prompt'] and kwargs==request['options']
  return values
 def verify(grid,text):
  c=verification_queue.pop(0);assert text==c['prediction']['text']
  return Prediction(**c['verification']['prediction']),c['verification']['detail']
 rebuilt=build_case(row,saved,saved['variant'],predict,verify)
 assert not pending and not verification_queue and rebuilt=={k:v for k,v in saved.items() if k!='test_binding'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--methods',nargs='+');a=p.parse_args()
 versions={}
 for version in ['v3']:
  rows={}
  for file in (ROOT/'data/shared').rglob('*.jsonl'):
   for line in file.read_text().splitlines():
    r=json.loads(line)
    if 'sample_id' in r:rows[r['sample_id']]=r
  versions[version]=rows
 versions['7x7']={}
 for file in (ROOT/'data/test_7x7').glob('*.jsonl'):
  for line in file.read_text().splitlines():
   row=json.loads(line)
   if 'sample_id' in row:versions['7x7'][row['sample_id']]=row
 archives=json.loads((ROOT/'manifests/result_archives.json').read_text())['archives']
 count=paths=verification_records=candidate_paths=round_inputs=0
 pathwise_metrics={}; iterative_metrics={}; initial_cache={}
 def get_initial(model,split,sid):
  key=(model,split)
  if key not in initial_cache:
   file=ROOT/((f'results/test_7x7/baseline/{model}/{split}/cases.jsonl.gz') if split in ('test_single','test_double') else f'results/baseline/{model}/{split}/cases.jsonl.gz')
   with gzip.open(file,'rt') as stream:initial_cache[key]={c['sample_id']:c['initial']['text'] for line in stream for c in [json.loads(line)]}
  return initial_cache[key][sid]
 def verify_detail(c,candidate):
  detail=c['detail'];tags=detail['tags'];probs=detail['probabilities']
  assert len(tags)==len(probs)==len(actions_of(candidate))+1
  for tag,p in zip(tags,probs):
   assert all(math.isfinite(x) and 0<=x<=1 for x in p) and abs(sum(p)-1)<1e-5
   assert tag==max(range(6),key=lambda i:p[i])
  assert aggregate(tags,len(actions_of(candidate)))==c['prediction']['text']
  assert detail.get('executor_used') is False
 def path_check(row,pred,scoring):
  result,actual=score_path(row,Prediction(**pred),72)
  assert json.loads(json.dumps(actual['execution']))==scoring['execution']
  return result
 for item in archives:
  method=item.get('method',item['path'].split('/')[1])
  kind=item.get('kind','legacy')
  if a.methods and method not in a.methods:continue
  file=ROOT/item['path'];assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256'],item['path']
  version='7x7' if method=='test_7x7' else 'v3'
  if method=='test_7x7':
   family=Path(item['path']).parts[2]
   kind='pathwise_verification' if family in ('verify','verify_raw') else 'iterative_repair' if family=='repair' else 'baseline'
  rows=versions[version];n=0;truths=[];predictions=[];panel_records=defaultdict(lambda:([],[]))
  route_counts=defaultdict(lambda:dict(success=0,feasible=0,optimal=0));models={'t5_base','t5_small','flan_t5_base','flan_t5_small'}
  parts=Path(item['path']).parts;model=next((v for v in parts if v in models),None)
  split=next((v for v in parts if v in ('dev','test_id','test_ood','test_single','test_double')),None)

  with gzip.open(file,'rt') as stream:
   for line in stream:
    c=json.loads(line);n+=1;row=rows[c['sample_id']]
    if kind=='pathwise_verification':
     candidate=row['candidate_plan'] if c['panel']=='C140' else get_initial(model,split,c['sample_id'])
     truth=execute(grid_from_record(row),candidate).verification_label
     verify_detail(c,candidate)
     if '/raw/' not in item['path'] and '/verify_raw/' not in item['path']:
      labels,outputs=panel_records[c['panel']];labels.append(truth);outputs.append(c['prediction']['text'])
      verification_records+=1
     continue
    if kind=='iterative_repair':
     replay_iterative(row,c)
     path_check(row,c['initial'],c['initial_scoring']);paths+=1
     panel='generated' if row['task']=='GENERATE' else 'controlled_repair'
     for key,route in c['routes'].items():
      result=path_check(row,route['prediction'],route['scoring']);paths+=1
      assert (result.success,result.feasible)==(route['success'],route['feasible'])
      total=route_counts[panel,key];total['success']+=result.success;total['feasible']+=result.feasible
      total['optimal']+=result.success and len(route['prediction']['text'].split())==row['shortest_distance']
      assert len(route['candidates'])<=(3 if c['variant']=='single3' else 6)
      assert len(route['rounds'])<=(2 if c['variant']=='iterative3' else 1)
      for candidate in route['candidates']:
       result=path_check(row,candidate['prediction'],candidate['scoring']);candidate_paths+=1
       assert (result.success,result.feasible)==(candidate['success'],candidate['feasible'])
       if candidate['prediction']['failure'] is None:verify_detail(candidate['verification'],candidate['prediction']['text'])
      for rnd in route['rounds']:
       truth=execute(grid_from_record(row),rnd['input_prediction']['text']).verification_label;round_inputs+=1
       assert truth==rnd['input_truth_feedback']
       if route['feedback_source']=='executor':assert rnd['feedback']==truth
       outcome=c['outcomes'][key]
       assert outcome['prediction']==route['prediction'] and outcome['success']==route['success']
     continue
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
  if panel_records:
   summary=json.loads((file.parent/'summary.json').read_text())
   for panel,(labels,outputs) in panel_records.items():
    metrics=aggregate_verification_metrics(labels,outputs)
    for key in ['classification_accuracy','macro_f1','first_error_localization_accuracy','error_type_accuracy','joint_diagnosis_accuracy']:
     assert metrics[key]==summary['panels'][panel][key],(method,panel,key)
   assert {k:len(v[0]) for k,v in panel_records.items()}=={'C140':140,'G60':60}
   pathwise_metrics[item['path']]={panel:aggregate_verification_metrics(*values) for panel,values in panel_records.items()}
  if route_counts:
   summary=json.loads((file.parent/'summary.json').read_text())
   for (panel,route),values in route_counts.items():
    feedback,strategy=route.split('_',1);m=summary['panels'][panel]['feedback_routes'][feedback]['repairs'][strategy]
    assert (values['success'],values['feasible'],values['optimal'])==(m['success_count'],m['feasible_count'],m['optimal_success_count'])
   iterative_metrics[item['path']]=len(route_counts)
  if truths:
   summary=json.loads((file.parent/'summary.json').read_text());metrics=aggregate_verification_metrics(truths,predictions)
   for key in ['classification_accuracy','macro_f1','first_error_localization_accuracy','error_type_accuracy','joint_diagnosis_accuracy']:
    assert metrics[key]==summary['fixed_verification']['self'][key],(method,key)
 print(json.dumps({'status':'passed','records_checked':count,'path_scores_replayed':paths,'verification_records_replayed':verification_records,'candidate_paths_replayed':candidate_paths,'round_inputs_replayed':round_inputs,'pathwise_panels_checked':len(pathwise_metrics)*2,'iterative_route_summaries_checked':sum(iterative_metrics.values()),'gpu_calls':0,'scope':'核对压缩证据哈希和执行评分；不重新运行神经网络或声称验证训练来源。'},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
