"""只接收开发记录的四维偏置校准；不会接收网格或执行器供判定。"""
import math
from collections import defaultdict
import torch

TAGS=(1,2,3,5)
NAMES=('obstacle_collision','out_of_bounds','invalid_action_token','goal_not_reached')


def margin(probabilities,tag):
    base=4 if tag==5 else 0
    return math.log(max(probabilities[tag],1e-30))-math.log(max(probabilities[base],1e-30))


def observations(records,tag):
    result=[]
    for row in records:
        if row.get('split')!='dev':raise ValueError('校准只接受dev，不得传入测试分区')
        if len(row['labels'])!=len(row['probabilities']):raise ValueError('概率与标签长度不一致')
        items=[]
        for y,p in zip(row['labels'],row['probabilities'],strict=True):
            if y==-100:continue
            if len(p)!=6 or any(not math.isfinite(x) or x<0 for x in p) or abs(sum(p)-1)>1e-5:
                raise ValueError('六类概率不合法')
            if (tag==5 and y in (4,5)) or (tag!=5 and y in (0,1,2,3)):
                items.append((margin(p,tag),int(y==tag)))
        counts={y:sum(t==y for _,t in items) for y in (0,1)}
        # 每条路径的每类总权重为1；再全局平衡两类，避免只在单条路径内平衡。
        result.extend((score,y,1/counts[y]) for score,y in items)
    return result


def fit_one(records,tag):
    items=observations(records,tag);totals={y:sum(w for _,t,w in items if t==y) for y in (0,1)}
    if not all(totals.values()):raise ValueError('每种偏置需同时有开发正负证据；这是输入要求，不是性能门槛')
    grouped=defaultdict(lambda:[0.,0.])
    for score,y,w in items:grouped[score][y]+=.5*w/totals[y]
    values=sorted(grouped)
    # score>bias判错；候选为相邻分数中点、两端及0。不搜索四维联合网格。
    fn=0.;fp=sum(v[0] for v in grouped.values())
    choices=[(fn+fp,values[0]-1)]
    for i,v in enumerate(values):
        fn+=grouped[v][1];fp-=grouped[v][0]
        threshold=(v+values[i+1])/2 if i+1<len(values) else v+1
        choices.append((max(0.,fn+fp),threshold))
    zero=sum(.5*w/totals[y] for score,y,w in items if (score>0)!=bool(y))
    choices.append((zero,0.))
    loss,bias=min(choices,key=lambda x:(round(x[0],12),abs(x[1]),x[1]))
    return {'bias':bias,'balanced_development_error':loss,'zero_bias_error':zero,
            'positions':len(items),'positive_positions':sum(y for _,y,_ in items),
            'positive_record_mass':totals[1],'negative_record_mass':totals[0]}


def fit(records):
    if not records or len({r['sample_id'] for r in records})!=len(records):raise ValueError('开发记录为空或ID重复')
    values={name:fit_one(records,t) for name,t in zip(NAMES,TAGS,strict=True)}
    return {'biases':[values[name]['bias'] for name in NAMES],'heads':values,
            'records':len(records),'fit_split':'dev','four_dimensional_joint_search':False}


def apply(logits,biases):
    if len(biases)!=4:raise ValueError('只允许四个全局偏置')
    if not all(math.isfinite(float(b)) and abs(float(b))<100 for b in biases):raise ValueError('偏置需有限且不破坏协议mask')
    shift=logits.new_tensor([0.,biases[0],biases[1],biases[2],0.,biases[3]])
    return logits-shift


def decode_probabilities(probabilities,biases):
    # 用于保存结果的CPU重放；正式前向直接校准原始logits。
    scores=torch.tensor([[math.log(max(p,1e-30)) if p>0 else -1e4 for p in row] for row in probabilities])
    return apply(scores,biases).argmax(-1).tolist()
