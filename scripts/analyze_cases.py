#!/usr/bin/env python3
"""从基线和当前验证／迭代修复的保存预测提取案例；仅CPU执行评分。"""
from pathlib import Path
import json,sys,gzip
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from baseline.common.executor import execute
from baseline.common.data_schema import grid_from_record
from baseline.common.metrics import parse_verification_label

@lru_cache(maxsize=8)
def compressed_cases(path):
    with gzip.open(path, 'rt') as stream:
        return {row['sample_id']:row for line in stream for row in [json.loads(line)]}

def read(path):
    if path.is_file():return json.loads(path.read_text())
    archive=path.parent.parent/'cases.jsonl.gz'
    return compressed_cases(archive)[path.stem]
def main():
    result=[]
    rules=[
      ('自然碰撞经两轮修复成功','test_id','iterative','self_hard',lambda r,c,a,b:not a.success and b.success and len(c['routes']['self_hard']['rounds'])==2),
      ('基线验证漏检使无效路径被保留','test_id','baseline','self_prefix',lambda r,c,a,b:not a.success and c['self_verification']['effective_label']=='valid'),
      ('基线首错位置误报','test_id','baseline','self_prefix',lambda r,c,a,b:not a.success and (p:=parse_verification_label(c['self_verification']['effective_label'])) is not None and not p.valid and p.step!=a.first_error_step),
      ('验证误报时保留原有效路径','test_id','iterative','self_hard',lambda r,c,a,b:a.success and c['self_verification']['effective_label']!='valid' and b.success and c['initial']['text']==c['outcomes']['self_hard']['prediction']['text']),
      ('双错路径修复后仍失败','test_ood','iterative','self_hard',lambda r,c,a,b:r['task']=='VERIFY' and not b.success and c['initial']['text']!=c['outcomes']['self_hard']['prediction']['text']),
      ('修复成功但仍有多余动作','test_id','iterative','self_hard',lambda r,c,a,b:b.success and len(b.actions)>r['shortest_distance']),
    ]
    for title,split,method,route,predicate in rules:
        rows=[]
        for role in ('generate','repair_seeds'):
            rows += [json.loads(line) for line in (ROOT/f'data/shared/{split}_{role}.jsonl').read_text().splitlines()]
        folder=ROOT/(f'results/baseline/t5_base/{split}' if method=='baseline' else f'results/improvement_repair_iterative_after_multitask_pathwise/t5_base/{split}/iterative3')
        for row in sorted(rows,key=lambda r:r['sample_id']):
            path=folder/'cases'/(row['sample_id']+'.json');case=read(path);grid=grid_from_record(row)
            initial=execute(grid,case['initial']['text']);final=execute(grid,case['outcomes'][route]['prediction']['text'])
            if predicate(row,case,initial,final):
                result.append(dict(title=title,split=split,source=(path if path.exists() else folder/'cases.jsonl.gz').relative_to(ROOT).as_posix(),route=route,row=row,
                    initial=case['initial'],final=case['outcomes'][route]['prediction'],initial_trace=initial.to_dict(),final_trace=final.to_dict(),
                    feedback=case['self_verification']['effective_label'],rounds=case.get('routes',{}).get(route,{}).get('rounds',[])))
                break
        else:raise ValueError('没有实际案例：'+title)
    out=ROOT/'results/analysis';out.mkdir(exist_ok=True)
    (out/'cases.json').write_text(json.dumps({'selection':'按固定条件及sample_id选首个真实记录；说明性分析，不增加样本。','cases':result},ensure_ascii=False,indent=2)+'\n')
    text='# 生成、验证与迭代修复的真实案例\n\n以下案例来自T5-base保存预测。执行器只用于离线说明，未改写模型反馈。\n\n'
    for i,item in enumerate(result,1):
        r=item['row'];text+=f"## {i}. {item['title']}\n\n来源：[{r['sample_id']}](../{item['source']})；分区`{item['split']}`，路线`{item['route']}`。\n\n"
        grid=grid_from_record(r);world=[['.' for _ in range(grid.cols)] for _ in range(grid.rows)]
        for a,b in grid.obstacles:world[a][b]='#'
        world[grid.start[0]][grid.start[1]]='S';world[grid.goal[0]][grid.goal[1]]='G'
        text+='零基坐标(行,列)，S起点、G目标、#障碍：\n\n```text\n  '+' '.join(map(str,range(grid.cols)))+'\n'+'\n'.join(str(j)+' '+' '.join(v) for j,v in enumerate(world))+'\n```\n\n'
        text+=f"最短距离{r['shortest_distance']}；参考路径`{' '.join(r['reference_plan'])}`。\n\n模型反馈：`{item['feedback']}`。\n\n"
        for label,key in [('修复前','initial'),('修复后','final')]:
            tr=item[key+'_trace'];text+=f"### {label}\n\n路径：`{item[key]['text'] or '(空)'}`；真实标签：`{tr['verification_label']}`。\n\n| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |\n| --- | --- | --- | --- | --- | --- |\n"
            for step in tr['full_trace']:
                text+='| '+' | '.join(str(v) for v in [step['step'],step['action'] or 'END',step['position_before'],step['attempted_position'],step['position_after'],step['error_reason'] or '合法'])+' |\n'
            text+='\n'
        if item['rounds']:
            text+='### 轮次记录\n\n| 轮次 | 工作输入 | 使用反馈 | 候选数 | 该轮保留路径 |\n| --- | --- | --- | --- | --- |\n'
            for rnd in item['rounds']:text+=f"| {rnd['number']} | `{rnd['input_prediction']['text']}` | `{rnd['feedback'].replace('|','／')}` | {len(rnd['candidate_indices'])} | `{rnd['final_prediction']['text']}` |\n"
            text+='\n'
        if r.get('error_events'):text+='构造事件：`'+json.dumps(r['error_events'],ensure_ascii=False)+'`。修复后首错变化不能单独证明只消除了某个独立事件。\n\n'
        text+='首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。\n\n'
    (ROOT/'docs/case_studies.md').write_text(text)
    print('已提取',len(result),'个主线案例；无模型前向。')
if __name__=='__main__':main()
