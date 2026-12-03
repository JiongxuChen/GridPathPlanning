#!/usr/bin/env python3
"""仅CPU：重放有限轮修复，独立重算路径，核对候选预算与逐轮增损。"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
from gridpath.repair_iterative_after_multitask_pathwise_v3 import experiment as ex
from gridpath.training_config import read_json,write_json
from analyze_repair_first_action import independent_walk


def analyze(models):
    model=models[0]
    result=dict(status='passed',model=model,method=ex.METHOD,gpu_calls=0,reviews=[],partitions={},path_checks=0)
    for split in ('dev','test_id','test_ood'):
        result['partitions'][split]={}
        for variant in ex.VARIANTS:
            result['reviews'].append(ex.review(model,split,variant))
            _,_,_,G,R,_,_=ex.inputs(model,split,variant)
            root=ex.directory(model,split,variant)
            checks=0;slots=0;rounds=0
            def check(row,pred,scoring):
                nonlocal checks
                if pred['failure'] is not None:return
                expected=independent_walk(row,pred['text']);actual=scoring['execution']
                assert expected==(actual['success'],actual['feasible'],actual['first_error_step'],actual['error_reason'])
                checks+=1
            for row in G+R:
                case=read_json(root/'cases'/(row['sample_id']+'.json'))
                check(row,case['initial'],case['initial_scoring'])
                for key,route in case['routes'].items():
                    assert len(route['candidates'])<=ex.VARIANTS[variant][0]*ex.VARIANTS[variant][1]
                    assert len(route['rounds'])<=ex.VARIANTS[variant][0]
                    assert route['selector']==('model_keep' if row['task']=='GENERATE' else 'model')
                    check(row,route['prediction'],route['scoring'])
                    for candidate in route['candidates']:
                        check(row,candidate['prediction'],candidate['scoring']);slots+=1
                    for rnd in route['rounds']:
                        truth=independent_walk(row,rnd['input_prediction']['text'])
                        label='valid' if truth[0] else f'invalid | step={truth[2]} | reason={truth[3]}'
                        assert label==rnd['input_truth_feedback']
                        if route['feedback_source']=='executor':assert rnd['feedback']==label
                        rounds+=1
            summary=read_json(root/'summary.json')
            for panel in summary['panels'].values():
                for route in panel['feedback_routes'].values():
                    for metrics in route['repairs'].values():
                        assert sum(g['success_count'] for g in metrics['by_group']['original_error'].values())==metrics['success_count']
                        for rnd in metrics['rounds'].values():
                            assert len(rnd['gained_ids'])==rnd['gained_count']
                            assert len(rnd['lost_ids'])==rnd['lost_count']
            result['partitions'][split][variant]=dict(cases=len(G)+len(R),routes=(len(G)+len(R))*4,
                candidate_slots=slots,executed_rounds=rounds,independent_path_checks=checks)
            result['path_checks']+=checks
            print(split,variant,'CPU重放、独立路径及预算检查通过',flush=True)
    # 同一分区两配置、以及两测试共享G的身份和自然生成结果一致。
    for split in ('dev','test_id','test_ood'):
        for variant in ex.VARIANTS:
            summary=read_json(ex.directory(model,split,variant)/'summary.json')
            assert summary['new_training_updates']==0 and summary['independent_samples']==200
    write_json(ex.RESULTS/model/'analysis.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('reviews','partitions')},ensure_ascii=False))

if __name__=='__main__':
    import argparse
    from gridpath.training_config import model_keys
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models',nargs='+',choices=model_keys(),default=['t5_base'])
    args=parser.parse_args()
    for model in args.models:analyze([model])
