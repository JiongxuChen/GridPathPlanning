#!/usr/bin/env python3
"""CPU复核递推多任务保存结果；不运行模型、不更改训练/评价产物。"""
import json,math,sys
from collections import Counter
from pathlib import Path
import statistics
import time
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path.insert(0,str(ROOT/'src'))
from gridpath.training_config import read_json,write_json,sha256
from gridpath.baseline_v3.data import load,SPLITS
from gridpath.experiments.data import canonical_row
from gridpath.planning.protocol import actions_of,aggregate
from gridpath.metrics import aggregate_verification_metrics,parse_verification_label
from gridpath.data_schema import grid_from_record
from gridpath.inference import Prediction,score_path
from gridpath.coordinate_verifier.targets import coordinate_metrics,coordinate_targets
from gridpath.verify_v3.reporting import verify_pair
from gridpath.verify_multitask_tracker import METHOD,ABLATION,config
from gridpath.verify_multitask_tracker.preparation import source_integrity


def main():
    began=time.perf_counter();data=load();sources={};reports={};training={};paired={};examples=[]
    verification_n=scoring_n=coordinate_n=0
    methods=['v3','improvement_verify_multitask_v3','improvement_verify_multitask_no_aux_v3',METHOD,ABLATION]
    for m in (METHOD,ABLATION):
        cfg,path,binding=config.completed_model(m,'t5_base')
        done=read_json(path.parent/'completed.json')
        assert done['state']['global_step']==750 and done['state']['consumed_examples']==3000
        curves={}
        for step in (250,500,750):
            p=path.parent/f'evaluations/step_{step:04d}.json';v=read_json(p);sources[str(p.relative_to(ROOT))]=sha256(p)
            assert v['fingerprint']==binding['fingerprint'] and v['count']==200
            curves[str(step)]={k:{'metrics':b['metrics'],'coordinates':b['coordinate_metrics'],
                'spatial':b['spatial_auxiliary_diagnostics']} for k,b in v['panels'].items()}
        # 仅读取一个头参数作融合界限分析，不加载/运行网络。
        from safetensors import safe_open
        with safe_open(path/'model.safetensors',framework='pt',device='cpu') as f:
            bias=float(f.get_tensor('classifier.continue_bias'))
        training[m]={'state':done['state'],'fingerprint':binding['fingerprint'],'curves':curves,'continue_bias':bias}
    for split in SPLITS:
        reports[split]={};maps={};spatial={}
        for m in methods:
            root=ROOT/f'results/{m}/t5_base/{split}';p=root/'summary.json';r=read_json(p)
            sources[str(p.relative_to(ROOT))]=sha256(p)
            if m!='v3':verify_pair(ROOT/f'results/v3/t5_base/{split}',root)
            cases={p.stem:read_json(p) for p in (root/'cases').glob('*.json')}
            fixed={p.stem:read_json(p) for p in (root/'verification_cases').glob('*.json')};maps[m]=cases
            reports[split][m]={'C140':r['fixed_verification']['self'],'G60':r['panels']['generated']['verification']['self'],
                'hard':r['fixed_hard_verification'],'natural_collisions':r['real_collision_verification'],
                'coordinates':r.get('auxiliary_coordinate_metrics'), 'state':r.get('state_diagnostics'),
                'spatial':r.get('spatial_auxiliary_diagnostics'),'performance':r['performance'],
                'repairs':{panel:{v:b['feedback_routes'][v]['repairs'] for v in ('self','executor')} for panel,b in r['panels'].items()}}
            if m not in (METHOD,ABLATION):continue
            assert read_json(ROOT/f'results/{m}/review_{split}.json')['status']=='passed'
            assert r['record_budget']['independent_samples']==200 and r['record_budget']['planned_records']==820
            panel_rows={'fixed_C140':data[split+'_verify'],
                'generated_G60':[canonical_row({**row,'task':'VERIFY','candidate_plan':actions_of(cases[row['sample_id']]['initial']['text'])}) for row in data[split+'_generate']]}
            collision_details=[];pair_scores=[]
            for panel,rows in panel_rows.items():
                selected=[(fixed if panel=='fixed_C140' else cases)[row['sample_id']] for row in rows]
                labels=[row['target_text'] for row in rows];predictions=[c['self_verification']['effective_label'] for c in selected]
                actual=aggregate_verification_metrics(labels,predictions)
                expected=r['fixed_verification']['self'] if panel=='fixed_C140' else r['panels']['generated']['verification']['self']
                assert all(actual[k]==expected[k] for k in actual)
                coords=coordinate_metrics(rows,selected);assert coords==r['auxiliary_coordinate_metrics'][panel]
                coordinate_n+=coords['supervised_positions'];verification_n+=len(rows)
                for row,c in zip(rows,selected,strict=True):
                    detail=c['self_verification']['detail'];n=len(row['candidate_plan']);tags=detail['tags']
                    assert aggregate(tags,n)==c['self_verification']['effective_label']
                    for i,coord in enumerate(detail['coordinate_predictions']):
                        assert coord==[max(range(8),key=lambda j:detail[k][i][j])-1 for k in ('row_probabilities','col_probabilities')]
                    targets_for_auc=coordinate_targets(grid_from_record(row),row['candidate_plan'],row['trace_labels'])
                    for i,(rr,cc) in enumerate(zip(targets_for_auc['row_labels'],targets_for_auc['col_labels'],strict=True)):
                        if rr==-100:continue
                        for j,ob in enumerate(sorted(grid_from_record(row).obstacles)):
                            pair_scores.append(((rr-1,cc-1)==ob,detail['obstacle_match_probabilities'][i][j]))
                    truth=parse_verification_label(row['target_text'])
                    if truth.valid or truth.reason.value!='obstacle_collision':continue
                    at=truth.step-1;grid=grid_from_record(row)
                    targets=coordinate_targets(grid,row['candidate_plan'],row['trace_labels'])
                    point=(targets['row_labels'][at]-1,targets['col_labels'][at]-1)
                    index=sorted(grid.obstacles).index(point)
                    p=detail['obstacle_match_probabilities'][at][index]
                    maximum=max(detail['obstacle_match_probabilities'][at])
                    # 每类文本残差范围[-.5,.5]，相对continue至多补偿1 logit。
                    raw=math.log(maximum/(1-maximum));blocked=raw-training[m]['continue_bias']+1<0
                    collision_details.append({'panel':panel,'sample_id':row['sample_id'],'truth':row['target_text'],
                        'prediction':c['self_verification']['effective_label'],'correct_obstacle_probability':p,
                        'max_obstacle_probability':maximum,'text_residual_cannot_outvote_continue':blocked})
                    if m==METHOD and split=='test_id' and panel=='fixed_C140' and row.get('unchecked_endpoint_is_goal') and c['self_verification']['effective_label']=='valid':
                        pathcase=cases[row['sample_id']]
                        if len(examples)<1 and pathcase['outcomes']['executor_prompt']['success']:
                            examples.append({'kind':'collision_missed','split':split,'row':row,
                                'truth':row['target_text'],'prediction':c['self_verification']['effective_label'],
                                'probability':p,'coordinate_truth':point,'coordinate_prediction':detail['coordinate_predictions'][at],
                                'continuous_coordinate':detail['continuous_coordinate_predictions'][at],
                                'repairs':{b:body['success'] for b,body in pathcase['outcomes'].items()}})
            for row in data[split+'_generate']+data[split+'_repair_seeds']:
                c=cases[row['sample_id']]
                for branch in ['initial']+list(c['outcomes']):
                    if branch=='initial':pred=c['initial'];saved=c['initial_scoring']
                    else:pred=c['outcomes'][branch]['prediction'];saved=c['outcomes'][branch]['scoring']
                    _,score=score_path(row,Prediction(**pred),72)
                    assert json.loads(json.dumps(score))==saved,(m,split,row['sample_id'],branch);scoring_n+=1
            positives=[p for y,p in pair_scores if y];negatives=[p for y,p in pair_scores if not y]
            auc=sum((p>n)+.5*(p==n) for p in positives for n in negatives)/(len(positives)*len(negatives))
            spatial[m]={'obstacle_pair_roc_auc':auc,'negative_probability_range':[min(negatives),max(negatives)],
                'true_collision_steps':collision_details,
                'collision_probability_range':[min(x['correct_obstacle_probability'] for x in collision_details),
                                               max(x['correct_obstacle_probability'] for x in collision_details)],
                'median_collision_probability':statistics.median(x['correct_obstacle_probability'] for x in collision_details),
                'text_residual_cannot_outvote_continue_count':sum(x['text_residual_cannot_outvote_continue'] for x in collision_details)}
        paired[split]={'spatial_trace':spatial}
        for reference in ('improvement_verify_multitask_v3',ABLATION):
            selected={}
            for panel,key in [('G60','generate'),('invalid80','repair_seeds')]:
                selected[panel]={}
                for branch in ('self_prompt','self_prefix'):
                    wins=[];losses=[]
                    for row in data[split+'_'+key]:
                        sid=row['sample_id'];a=maps[METHOD][sid]['outcomes'][branch]['success'];b=maps[reference][sid]['outcomes'][branch]['success']
                        if a and not b:wins.append(sid)
                        if b and not a:losses.append(sid)
                    selected[panel][branch]={'gained_ids':wins,'lost_ids':losses,'gained':len(wins),'lost':len(losses),'net':len(wins)-len(losses)}
            paired[split][reference]=selected
        if split=='test_id':
            for row in data[split+'_generate']:
                sid=row['sample_id'];c=maps[METHOD][sid];truth=parse_verification_label(c['executor_feedback'])
                if truth.valid or truth.reason.value!='out_of_bounds':continue
                at=truth.step-1;d=c['self_verification']['detail'];a=maps[ABLATION][sid]
                examples.append({'kind':'boundary_overridden','row':row,'candidate':c['initial']['text'],'truth':c['executor_feedback'],
                    'main_prediction':c['self_verification']['effective_label'],'ablation_prediction':a['self_verification']['effective_label'],
                    'state_at_error':d['continuous_coordinate_predictions'][at],'boundary_probability':d['boundary_probabilities'][at],
                    'continue_probability':d['probabilities'][at][0],'out_of_bounds_probability':d['probabilities'][at][2],
                    'main_prefix':c['outcomes']['self_prefix'],'ablation_prefix':a['outcomes']['self_prefix']})
    # 核对每路径平衡后的跨记录正负权重；不改损失或训练。
    positive_mass=negative_mass=active=0
    for row in data['train_verify']:
        t=coordinate_targets(grid_from_record(row),row['candidate_plan'],row['trace_labels'])
        positions=[i for i,v in enumerate(t['row_labels']) if v!=-100]
        if not positions:continue
        active+=1
        blocked=set(grid_from_record(row).obstacles)
        positive=sum((t['row_labels'][i]-1,t['col_labels'][i]-1) in blocked for i in positions)
        negative=len(positions)*len(blocked)-positive
        classes=int(positive>0)+int(negative>0)
        positive_mass+=int(positive>0)/classes
        negative_mass+=int(negative>0)/classes
    entries=read_json(config.LEDGER)['entries'];es=[e for e in entries if 'multitask_tracker' in e['label']]
    result={'status':'passed','gpu_calls':0,'verification_predictions_recomputed':verification_n,
        'path_scores_recomputed':scoring_n,'unique_supervised_coordinate_positions_checked':coordinate_n,
        'existing_source_integrity':source_integrity(),'training':training,'metrics':reports,'paired':paired,'examples':examples,
        'collision_objective_record_balance':{'records_with_spatial_supervision':active,
            'positive_loss_mass':positive_mass,'negative_loss_mass':negative_mass,
            'positive_fraction':positive_mass/(positive_mass+negative_mass)},
        'resources':{'new_sessions':es,'new_wall_seconds':sum(e['wall_seconds'] for e in es),
            'project_gpu_hours':sum(e['wall_seconds'] for e in entries)/3600},
        'source_sha256':sources,'cpu_seconds':time.perf_counter()-began}
    write_json(ROOT/f'results/{METHOD}/analysis.json',result)
    print(json.dumps({k:result[k] for k in ('status','gpu_calls','verification_predictions_recomputed','path_scores_recomputed',
        'unique_supervised_coordinate_positions_checked','existing_source_integrity','collision_objective_record_balance','cpu_seconds')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
