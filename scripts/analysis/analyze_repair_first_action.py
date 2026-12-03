#!/usr/bin/env python3
"""只重放已有路径、统计配对收益；不加载模型、不接触参考实现作者目录。"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
from gridpath.repair_first_action_v3.experiment import inputs, review, RESULTS
from gridpath.training_config import read_json,write_json

DELTAS={'up':(-1,0),'down':(1,0),'left':(0,-1),'right':(0,1)}


def independent_walk(row,text):
    position=tuple(row['start']);obstacles=set(map(tuple,row['obstacles']))
    h,w=row['grid_size'];actions=text.split()
    for step,action in enumerate(actions,1):
        if action not in DELTAS:return False,False,step,'invalid_action_token'
        dr,dc=DELTAS[action];nxt=(position[0]+dr,position[1]+dc)
        if not(0<=nxt[0]<h and 0<=nxt[1]<w):return False,False,step,'out_of_bounds'
        if nxt in obstacles:return False,False,step,'obstacle_collision'
        position=nxt
    success=position==tuple(row['goal'])
    return success,True,None if success else len(actions)+1,None if success else 'goal_not_reached'


def main():
    value=dict(method='improvement_repair_first_action_v3',model='t5_base',gpu_calls=0,
        analysis_type='saved_predictions_only',splits={})
    total=0
    for split in ('dev','test_id','test_ood'):
        checked=review('t5_base',split)
        _,_,_,G,R,_,_=inputs('t5_base',split)
        root=RESULTS/'t5_base'/split
        cases={r['sample_id']:read_json(root/'cases'/(r['sample_id']+'.json')) for r in G+R}
        raw_paths=0;identical=0;source_identical=0
        for row in G+R:
            c=cases[row['sample_id']]
            for source in ('self','executor'):
                identical+=c['outcomes'][source+'_prefix']['prediction']==c['outcomes'][source+'_grammar']['prediction']
            for label,outcome in [('initial',dict(prediction=c['initial'],scoring=c['initial_scoring'])),*c['outcomes'].items()]:
                actual=independent_walk(row,outcome['prediction']['text'])
                stored=outcome['scoring']['execution']
                assert actual==(stored['success'],stored['feasible'],stored['first_error_step'],stored['error_reason']),(split,row['sample_id'],label)
                if label!='initial':
                    assert outcome['success']==(actual[0] and not outcome['scoring']['interface_failure'])
                    assert outcome['feasible']==(actual[1] and not outcome['scoring']['interface_failure'])
                raw_paths+=1
            for variant in ('prompt','prefix','grammar','avoid'):
                source_identical+=c['outcomes']['self_'+variant]['prediction']==c['outcomes']['executor_'+variant]['prediction']
        summary=read_json(root/'summary.json')
        losses={panel:summary['panels'][panel]['paired_comparisons']['self']['avoid_vs_prefix']['lost_ids']
            for panel in ('generated','controlled_repair')}
        loss_details={p:[dict(sample_id=sid,truth=cases[sid]['executor_feedback'],feedback=cases[sid]['self_verification']['effective_label']) for sid in ids] for p,ids in losses.items()}
        entry=dict(cpu_review=checked,independent_raw_path_checks=raw_paths,
            prefix_grammar_identical_predictions=identical,prefix_grammar_comparisons=280,
            self_executor_identical_predictions=source_identical,self_executor_comparisons=560,
            paired_losses=loss_details,performance=summary['performance'])
        value['splits'][split]=entry;total+=raw_paths
        print(split,raw_paths,'raw paths checked;',identical,'/280 prefix=grammar',flush=True)
    value['independent_raw_path_checks']=total
    value['status']='passed'
    write_json(RESULTS/'analysis.json',value)
    print(json.dumps(dict(status='passed',raw_path_checks=total,gpu_calls=0),ensure_ascii=False))


if __name__=='__main__':main()
