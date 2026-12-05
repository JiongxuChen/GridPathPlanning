"""G60+C140：200独立记录；同一C-invalid80共享验证和四路修复。"""
from collections import Counter
from pathlib import Path
import json
import random
import time

from baseline.common.training_config import read_json, read_rows, write_json, sha256, digest
from baseline.common.data_schema import grid_from_record, layout_id, layout_split, environment_id
from baseline.common.types import Grid, ErrorReason
from baseline.common.bfs import shortest_path
from baseline.common.executor import execute
from baseline.records import data as common
from baseline.planning.events import choices, apply_events, safe_loop, double_events, event_from_dict, goal_endpoint

from baseline.support.layout import WorkspacePath
ROOT = WorkspacePath(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()))
DIRECTORY = ROOT / 'data/shared'
MANIFEST = ROOT / 'manifests/dataset.json'
SPLITS = ('dev', 'test_id', 'test_ood')
BRANCHES = common.BRANCHES
SEED = 4203026


def source_files():
    return [Path(__file__), ROOT/'configs/dataset.yaml', ROOT/'data/construction/context.json',
            ROOT/'src/baseline/planning/events.py', ROOT/'src/baseline/planning/protocol.py',
            ROOT/'src/baseline/records/data.py'] + [ROOT/f'src/baseline/common/{n}.py' for n in
            ('executor','bfs','types','data_schema','corruptions','prompts')] + [ROOT/'src/baseline/common/task_prompts.py']


def make_panels(original):
    rng = random.Random(SEED)
    train = original['train_generate'] + original['train_verify']
    train_layouts = {r['layout_id'] for r in train}
    # G60为冻结输入；候选采样避开构造上下文预留的开发布局。
    context=read_json(ROOT/'data/construction/context.json')
    dev_layouts=set(context['reserved_dev_layout_ids'])
    used=set(context['reserved_environment_ids'])
    cells = [(r,c) for r in range(6) for c in range(6)]
    panels = {s:{'generate':original[s+'_generate'], 'verify':[]} for s in SPLITS}

    def sample(split, index):
        bucket = 'dev' if split == 'dev' else 'test'
        forbidden = train_layouts | (dev_layouts if bucket=='test' else set())
        for _ in range(20000):
            blocked = frozenset(rng.sample(cells,index % 5 + 1))
            free = [p for p in cells if p not in blocked]
            start,goal = rng.sample(free,2)
            grid = Grid(6,6,blocked,start,goal)
            lid = layout_id(grid)
            if lid in forbidden or layout_split(lid,42)!=bucket or environment_id(grid) in used:continue
            ref = shortest_path(grid)
            if ref.reachable and 2 <= ref.distance <= 72:return grid,ref
        raise RuntimeError('v3有界环境采样超限')

    def reserve(grid, split):
        used.add(environment_id(grid))
        if split=='dev':dev_layouts.add(layout_id(grid))

    for split, targets in [('dev',('dev',)),('test_id',('test_id','test_ood'))]:
        for i in range(60):
            grid,ref = sample(split,i)
            candidate,event = (safe_loop(grid,ref.actions,['v3',environment_id(grid)]) if i<24 else (ref.actions,None))
            reserve(grid,split)
            for target in targets:
                panels[target]['verify'].append(common.new_row(grid,target,'VERIFY',candidate,positive_event=event))
        for reason in ErrorReason:
            for j in range(20):
                hard = reason != ErrorReason.GOAL_NOT_REACHED and j < 10
                for attempt in range(400):
                    grid,ref = sample(split,j+list(ErrorReason).index(reason))
                    identity = ['v3',split,reason.value,j,environment_id(grid)]
                    kind = ('insert_invalid_token' if reason==ErrorReason.INVALID_ACTION_TOKEN else 'return_block') if hard else None
                    pool = [e for e in choices(grid,ref.actions,reason,kind)
                            if goal_endpoint(grid,apply_events(ref.actions,[e]))==hard]
                    if not pool:continue
                    single = min(pool,key=lambda e:digest([42,identity,e.to_dict()]))
                    double = double_events(grid,ref.actions,reason,hard,identity) if split!='dev' else None
                    if split!='dev' and double is None:continue
                    reserve(grid,split)
                    for target in targets:
                        events = double if target=='test_ood' else [single]
                        panels[target]['verify'].append(common.new_row(grid,target,'VERIFY',apply_events(ref.actions,events),events))
                    break
                else:raise RuntimeError('无法满足C140单错/双错及硬负例配额：'+str(identity))
        for target in targets:
            rows = panels[target]['verify']
            rows.sort(key=lambda r:digest([42,'v3',r['sample_id']]))
            # 仅为C140无效子集的视图，保留同一个sample_id/task/候选，绝不新增独立REPAIR记录。
            panels[target]['repair_seeds'] = [r for r in rows if not r['is_valid']]
    return panels


def call_slots(split,g,c,r):
    if {x['sample_id'] for x in r}!={x['sample_id'] for x in c if not x['is_valid']}:raise ValueError('R80必须是C140无效子集')
    slots=[]
    def add(task,key,row,**extra):
        slots.append({'record_id':f'{split}:{key}:{row["sample_id"]}', 'task':task,
                      'source_sample_id':row['sample_id'],'independent_sample_id':row['sample_id'],**extra})
    for row in g:add('GENERATE','G',row)
    for row in g+c:add('VERIFY','V',row)
    for row in g+r:
        for branch in BRANCHES:add('REPAIR',branch,row,branch=branch,derived=True)
    assert len(slots)==820
    return slots


def _write(name,rows):
    path=DIRECTORY/(name+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
    text=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
    if path.exists() and path.read_text()!=text:raise ValueError('冻结数据不同，拒绝覆盖：'+name)
    if not path.exists():path.write_text(text)
    return {'path':str(path.relative_to(ROOT)),'sha256':sha256(path),'count':len(rows)}


def build():
    # 从冻结训练记录、G题目及构造上下文重建当前候选。
    original=common.construction_inputs()
    sources={str(p.relative_to(ROOT)):sha256(p) for p in source_files()}
    if MANIFEST.exists():
        old=read_json(MANIFEST)
        if old['sources']!=sources:raise ValueError('v3冻结来源发生变化；拒绝覆盖')
        for item in old['files'].values():
            if sha256(ROOT/item['path'])!=item['sha256']:raise ValueError('v3冻结文件损坏')
        return old
    began=time.perf_counter()
    groups={k:original[k] for k in ('train_generate','train_verify')}
    for split,panel in make_panels(original).items():
        groups.update({split+'_'+key:rows for key,rows in panel.items()})
        g,c,r=(panel[k] for k in ('generate','verify','repair_seeds'))
        groups[split+'_samples']=g+c
        groups[split+'_records']=call_slots(split,g,c,r)
    files={name:_write(name,rows) for name,rows in groups.items()}
    value={'version':'phase3.v3.G60_C140','sources':sources,'files':files,'seed':SEED,
           'train':{'GENERATE':3000,'VERIFY':1000,'REPAIR':0},
           'split_panels':{'G':60,'C':140,'C_valid':60,'C_invalid':80,'shared_repair_subset':80},
           'hard_negative_count':30,'hard_negatives_per_eligible_type':10,
           'single_error_atomic_events':1,'multi_error_atomic_events':2,
           'training_policy':'固定G3000/V1000顺序，各子集三遍，独立初始化',
           'test_pairing':'200相同环境；G和有效C相同，无效C为一次/两次独立原子事件',
           'gpu_calls':0}
    write_json(MANIFEST,value)
    write_json(ROOT/'manifests/data_construction_v3.json',{'seconds':time.perf_counter()-began,'gpu_calls':0})
    return value


def load(names=None):
    manifest=build()
    names=manifest['files'] if names is None else names
    return {name:read_rows(ROOT/manifest['files'][name]['path']) for name in names}


def audit():
    d=load();original=common.construction_inputs();assert d['train_generate']==original['train_generate'] and d['train_verify']==original['train_verify']
    train=d['train_generate']+d['train_verify']
    assert len(train)==4000 and len({r['sample_id'] for r in train})==4000
    train_layouts={r['layout_id'] for r in train};dev_layouts={r['layout_id'] for r in d['dev_samples']}
    assert not train_layouts & dev_layouts
    panels={}
    for split in SPLITS:
        g,c,r=(d[split+'_'+k] for k in ('generate','verify','repair_seeds'))
        samples=d[split+'_samples'];assert samples==g+c
        assert (len(g),len(c),len(r),len(samples))==(60,140,80,200)
        assert len({x['sample_id'] for x in samples})==len({x['environment_id'] for x in samples})==200
        assert g==original[split+'_generate']
        assert r==[x for x in c if not x['is_valid']]
        assert Counter(x['is_valid'] for x in c)=={True:60,False:80}
        assert Counter(x['error_reason'] for x in r)=={reason.value:20 for reason in ErrorReason}
        assert sum(bool(x.get('positive_construction')) for x in c if x['is_valid'])==24
        assert len({x['input_text'] for x in c})==140
        hard=Counter(x['error_reason'] for x in r if x['unchecked_endpoint_is_goal'])
        assert hard=={reason.value:10 for reason in ErrorReason if reason!=ErrorReason.GOAL_NOT_REACHED}
        if split!='dev':assert not (train_layouts|dev_layouts)&{x['layout_id'] for x in samples}
        for row in g:
            grid=grid_from_record(row);assert execute(grid,row['reference_plan']).success
            assert shortest_path(grid).distance==row['shortest_distance']==len(row['reference_plan'])
        for row in c:
            grid=grid_from_record(row);truth=execute(grid,row['candidate_plan'])
            assert truth.verification_label==row['target_text'] and row['trace_labels']==common.trace_labels(grid,row['candidate_plan'])
            if truth.success:continue
            events=[event_from_dict(e) for e in row['error_events']]
            assert list(apply_events(row['base_plan'],events))==row['candidate_plan']
            assert len(events)==row['atomic_error_count']==(2 if split=='test_ood' else 1)
            if len(events)==2:
                assert len({e.index for e in events})==2
                for event in events:
                    candidate=apply_events(row['base_plan'],[event])
                    assert not execute(grid,candidate).success
                    assert row['candidate_plan']!=list(candidate)
        slots=d[split+'_records']
        assert len(slots)==len({x['record_id'] for x in slots})==820
        assert Counter(x['task'] for x in slots)=={'GENERATE':60,'VERIFY':200,'REPAIR':560}
        assert len({x['independent_sample_id'] for x in slots})==200
        panels[split]={'G':60,'C':140,'valid':60,'invalid':80,'repair_denominator':80,
                       'invalid_per_reason':20,'hard':30,'hard_fraction':30/80,'hard_by_reason':dict(hard)}
    a={r['paired_id']:r for r in d['test_id_samples']};b={r['paired_id']:r for r in d['test_ood_samples']}
    assert len(a)==200 and a.keys()==b.keys()
    for key in a:
        assert a[key]['environment_id']==b[key]['environment_id'] and a[key]['reference_plan']==b[key]['reference_plan']
        if a[key]['task']=='GENERATE' or a[key]['is_valid']:assert a[key].get('candidate_plan')==b[key].get('candidate_plan')
    report={'status':'passed','train_records':4000,'independent_samples_per_split':200,'panels':panels,
            'paired_test_environments':200,'model_input_slots_per_split':820,'training_unchanged':True,'gpu_calls':0}
    write_json(ROOT/'manifests/data_audit_v3.json',report)
    return report
