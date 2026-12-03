#!/usr/bin/env python3
"""仅CPU：复核候选排序结果并比较两种冻结验证后端，不加载模型。"""
import sys
from pathlib import Path
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'src'))
from gridpath.repair_candidaterank_after_relationset_v3 import experiment as rel
from gridpath.repair_candidaterank_after_multitask_v3 import experiment as multi
from gridpath.training_config import read_json,write_json


def main():
    result={'gpu_calls':0,'model':'t5_base','splits':{}}
    for split in ('dev','test_id','test_ood'):
        print(rel.review('t5_base',split),flush=True)
        a=read_json(rel.directory('t5_base',split)/'summary.json')
        b=read_json(multi.directory('t5_base',split)/'summary.json')
        rows={}
        for panel in ('generated','controlled_repair'):
            _,_,_,G,R,_,_=rel.inputs('t5_base',split)
            samples=G if panel=='generated' else R
            pairs={};identical=0
            for row in samples:
                sid=row['sample_id'];x=read_json(rel.directory('t5_base',split)/'cases'/(sid+'.json'))
                y=read_json(multi.directory('t5_base',split)/'cases'/(sid+'.json'))
                assert x['row_digest']==y['row_digest'] and x['initial']==y['initial']
                identical+=1
                for fb in ('self','executor'):
                    for st in ('grammar','hard'):
                        key=fb+'_'+st
                        p=pairs.setdefault(key,{'gained_ids':[],'lost_ids':[]})
                        if x['outcomes'][key]['success'] and not y['outcomes'][key]['success']:p['gained_ids'].append(sid)
                        if y['outcomes'][key]['success'] and not x['outcomes'][key]['success']:p['lost_ids'].append(sid)
                for st in ('grammar','hard'):
                    assert x['outcomes']['self_'+st]['prediction']==x['outcomes']['executor_'+st]['prediction']
            for key,p in pairs.items():
                p['net_gain']=len(p['gained_ids'])-len(p['lost_ids'])
                fb,st=key.split('_',1)
                assert p['net_gain']==a['panels'][panel]['feedback_routes'][fb]['repairs'][st]['success_count']-b['panels'][panel]['feedback_routes'][fb]['repairs'][st]['success_count']
            rows[panel]={'same_original_cases':identical,'self_executor_final_predictions_identical':True,'relation_set_vs_multitask':pairs}
        result['splits'][split]=rows
    write_json(rel.RESULTS/'backend_comparison.json',result)
    print('两验证后端比较与relation_set三套CPU重放通过。')

if __name__=='__main__':main()
