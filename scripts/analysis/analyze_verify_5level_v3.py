#!/usr/bin/env python3
"""五配置结果CPU审计；不加载神经模型、不改训练或推理绑定。"""
import json
import math
import sys
import time
from pathlib import Path
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
from gridpath.baseline_v3.data import ROOT, SPLITS, load
from gridpath.data_schema import grid_from_record
from gridpath.executor import execute
from gridpath.inference import Prediction, score_path
from gridpath.metrics import aggregate_verification_metrics
from gridpath.planning.protocol import aggregate, actions_of
from gridpath.training_config import read_json, write_json, digest, sha256
from gridpath.verify_levels.representation import render
from gridpath.verify_set import config
from gridpath.verify_v3.reporting import verify_pair


def analyze():
    began = time.perf_counter()
    data = load()
    cfg, checkpoint, identity = config.completed_model(config.METHOD,'t5_base')
    run = read_json(checkpoint/'checkpoint.json')
    assert run['state']['global_step']==750 and run['state']['consumed_examples']==3000
    hashes = {}
    def checked(path, expected):
        path = path.resolve()
        if path not in hashes:
            hashes[path] = sha256(path)
        assert hashes[path]==expected, str(path)
    results = {}
    predictions = paths = probability_positions = 0
    for split in SPLITS:
        directory = ROOT/f'results/{config.METHOD}/t5_base/{split}'
        binding = read_json(directory/'binding.json')
        assert binding['V']==identity['fingerprint']
        assert digest({k:v for k,v in binding.items() if k!='fingerprint'})==binding['fingerprint']
        for path, expected in binding['sources'].items():
            checked(ROOT/path,expected)
        report = read_json(directory/'summary.json')
        assert report['fingerprint']==binding['fingerprint']
        assert read_json(directory.parents[1]/f'review_{split}.json')['status']=='passed'
        verify_pair(ROOT/f'results/v3/t5_base/{split}',directory)
        fixed = {p.stem:read_json(p) for p in (directory/'verification_cases').glob('*.json')}
        cases = {p.stem:read_json(p) for p in (directory/'cases').glob('*.json')}
        assert len(fixed)==len(cases)==140
        def audit_v(row,case,candidate):
            nonlocal predictions,probability_positions
            assert case['row_digest']==digest(row)
            grid = grid_from_record(row)
            truth = execute(grid,candidate).verification_label
            assert truth==case['executor_feedback']
            v = case['self_verification']
            assert v['prompt']==render(grid,candidate,'relation')
            assert v['detail']['executor_used'] is False and v['prediction']['failure'] is None
            tags = []
            for probs in v['detail']['probabilities']:
                assert len(probs)==6 and all(math.isfinite(x) and 0<=x<=1 for x in probs)
                assert abs(sum(probs)-1)<1e-5
                tags.append(max(range(6),key=probs.__getitem__))
            assert tags==v['detail']['tags']
            assert aggregate(tags,len(actions_of(candidate)))==v['prediction']['text']==v['effective_label']
            predictions += 1
            probability_positions += len(tags)
            return truth,v['effective_label']
        truths,predicted=[],[]
        for row in data[split+'_verify']:
            case = fixed[row['sample_id']]
            truth,pred = audit_v(row,case,row['candidate_plan'])
            truths.append(truth);predicted.append(pred)
        metrics = aggregate_verification_metrics(truths,predicted)
        for key,value in metrics.items():
            assert report['fixed_verification']['self'][key]==value,key
        for row in data[split+'_generate']:
            case = cases[row['sample_id']]
            audit_v(row,case,case['initial']['text'])
        for row in data[split+'_repair_seeds']:
            case,f = cases[row['sample_id']],fixed[row['sample_id']]
            assert case['self_verification']==f['self_verification']
        equivalent = 0
        for row in data[split+'_generate']+data[split+'_repair_seeds']:
            case = cases[row['sample_id']]
            for branch in ('prompt','prefix'):
                # 验证标签完全正确时，反馈修复路径也应与执行器分支逐字一致。
                assert case['outcomes']['self_'+branch]['prediction']==case['outcomes']['executor_'+branch]['prediction']
                equivalent += 1
            for branch,item in [('initial',case)]+list(case['outcomes'].items()):
                pred = case['initial'] if branch=='initial' else item['prediction']
                result,score = score_path(row,Prediction(**pred),72)
                score = json.loads(json.dumps(score))
                assert score==(case['initial_scoring'] if branch=='initial' else item['scoring'])
                assert result.success==(case['initial_success'] if branch=='initial' else item['success'])
                if branch!='initial':assert result.feasible==item['feasible']
                paths += 1
        paired = {}
        for method in ('improvement_verify_relation_v3','improvement_verify_rule_facts_v3'):
            other = ROOT/f'results/{method}/t5_base/{split}'
            details = []
            for sid,case in fixed.items():
                old = read_json(other/'verification_cases'/f'{sid}.json')
                if old['self_verification']['effective_label']!=case['executor_feedback']:
                    details.append(dict(sample_id=sid,truth=case['executor_feedback'],
                                        other_prediction=old['self_verification']['effective_label']))
            paired[method] = dict(C_exact_label_corrections=len(details),regressions=0,corrected_cases=details)
        results[split] = dict(C_metrics=metrics,self_executor_identical_repair_predictions=equivalent,
                              exact_C_labels=sum(t==p for t,p in zip(truths,predicted)),paired=paired)
    entries = read_json(config.LEDGER)['entries']
    sessions = [e for e in entries if e['label'].startswith(config.METHOD+':')]
    assert len(sessions)==5 and all(e['status']=='complete' for e in sessions)
    output = dict(status='passed',method=config.METHOD,gpu_calls=0,
        training_fingerprint=identity['fingerprint'],training_state=run['state'],
        verified_source_files=len(hashes),verification_predictions=predictions,
        probability_positions=probability_positions,replayed_path_scores=paths,
        same_G_and_executor_outputs=True,results=results,
        resource=dict(sessions=sessions,wall_seconds=sum(e['wall_seconds'] for e in sessions),
                      cumulative_GPU_hours=sum(e.get('wall_seconds',0) for e in entries)/3600),
        cpu_wall_seconds=time.perf_counter()-began)
    write_json(ROOT/f'results/{config.STUDY}/analysis.json',output)
    print(json.dumps({k:v for k,v in output.items() if k not in ('results','resource')},ensure_ascii=False,indent=2))


if __name__=='__main__':analyze()
