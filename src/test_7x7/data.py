"""7×7单错／双错固定测试面板；纯CPU，不改变任何6×6记录。"""
from collections import Counter
from pathlib import Path
import json
import random
import time
import statistics
import yaml
from baseline.common.training_config import ROOT, digest, sha256, read_json, read_rows, write_json
from baseline.common.types import Grid, ErrorReason
from baseline.common.bfs import shortest_path
from baseline.common.executor import execute
from baseline.common.data_schema import grid_from_record, environment_id, layout_id
from baseline.records.data import new_row, trace_labels
from baseline.planning.events import choices, apply_events, double_events, safe_loop, goal_endpoint, event_from_dict
from baseline.data import call_slots

DIRECTORY = ROOT/'data/test_7x7'
MANIFEST = ROOT/'manifests/test_7x7/dataset.json'
SPLITS = ('test_single', 'test_double')

def recipe():
    cfg = yaml.safe_load((ROOT/'configs/test_7x7.yaml').read_text())
    if (cfg['grid_size'] != [7,7] or cfg['training_grid_size'] != [6,6]
            or cfg['panels'] != dict(generate=60,candidates=140,valid=60,invalid=80)
            or cfg['new_training_records'] or cfg['new_training_updates'] or cfg['new_calibration_records']):
        raise ValueError('只允许固定7×7迁移测试，不训练、不校准')
    return cfg

def sources():
    paths = [Path(__file__),ROOT/'configs/test_7x7.yaml',ROOT/'src/baseline/planning/events.py',
             ROOT/'src/baseline/records/data.py',ROOT/'src/baseline/common/executor.py',
             ROOT/'src/baseline/common/data_schema.py',ROOT/'src/baseline/common/bfs.py']
    from baseline.common.provenance import sources as imported_sources
    return imported_sources('test_7x7_dataset',{str(p.relative_to(ROOT)):sha256(p) for p in paths})

def construct(cfg):
    rng = random.Random(cfg['seed']);used=set();layouts=set();counts=cfg['obstacle_counts'];cells=[(r,c) for r in range(7) for c in range(7)]
    groups={s:{'generate':[],'verify':[]} for s in SPLITS}
    def sample(index):
        for _ in range(20000):
            obstacles=frozenset(rng.sample(cells,counts[index%len(counts)]))
            start,goal=rng.sample([p for p in cells if p not in obstacles],2)
            grid=Grid(7,7,obstacles,start,goal);ref=shortest_path(grid)
            if (environment_id(grid) not in used and layout_id(grid) not in layouts and ref.reachable
                    and cfg['min_shortest_distance']<=ref.distance<=cfg['max_plan_actions']):return grid,ref
        raise RuntimeError('7×7有界采样耗尽')
    def reserve(grid):used.add(environment_id(grid));layouts.add(layout_id(grid))
    for index in range(60):
        grid,ref=sample(index);reserve(grid)
        for split in SPLITS:groups[split]['generate'].append(new_row(grid,split,'GENERATE'))
    for index in range(60):
        grid,ref=sample(index);reserve(grid)
        candidate,event=safe_loop(grid,ref.actions,['test_7x7',environment_id(grid)]) if index<cfg['nonoptimal_valid'] else (ref.actions,None)
        for split in SPLITS:groups[split]['verify'].append(new_row(grid,split,'VERIFY',candidate,positive_event=event))
    for ri,reason in enumerate(ErrorReason):
        for j in range(20):
            hard=reason!=ErrorReason.GOAL_NOT_REACHED and j<cfg['hard_negatives_per_eligible_type']
            for _ in range(400):
                grid,ref=sample(j+ri);identity=['test_7x7',cfg['seed'],reason.value,j,environment_id(grid)]
                kind=('insert_invalid_token' if reason==ErrorReason.INVALID_ACTION_TOKEN else 'return_block') if hard else None
                pool=[e for e in choices(grid,ref.actions,reason,kind) if goal_endpoint(grid,apply_events(ref.actions,[e]))==hard]
                if not pool:continue
                single=min(pool,key=lambda e:digest([cfg['seed'],identity,e.to_dict()]))
                double=double_events(grid,ref.actions,reason,hard,identity)
                if double is None:continue
                reserve(grid)
                for split,events in [('test_single',[single]),('test_double',double)]:
                    groups[split]['verify'].append(new_row(grid,split,'VERIFY',apply_events(ref.actions,events),events))
                break
            else:raise RuntimeError('7×7配额采样失败：'+str(identity))
    for split,panel in groups.items():
        for key in ('generate','verify'):panel[key].sort(key=lambda r:digest([cfg['seed'],'test_7x7',r['sample_id']]))
        panel['repair_seeds']=[r for r in panel['verify'] if not r['is_valid']]
        panel['samples']=panel['generate']+panel['verify']
        panel['records']=call_slots(split,panel['generate'],panel['verify'],panel['repair_seeds'])
    return {s+'_'+k:v for s,panel in groups.items() for k,v in panel.items()}

def build():
    cfg=recipe();current=sources()
    if MANIFEST.exists():
        value=read_json(MANIFEST)
        if value['sources']!=current or value['recipe']!=cfg:raise ValueError('7×7构造协议变化，拒绝覆盖冻结测试')
        for item in value['files'].values():
            if sha256(ROOT/item['path'])!=item['sha256']:raise ValueError('7×7文件哈希不符')
        return value
    begin=time.perf_counter();groups=construct(cfg);files={}
    for name,rows in groups.items():
        path=DIRECTORY/(name+'.jsonl');text=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_text()!=text:raise ValueError('拒绝覆盖不同的7×7数据')
        if not path.exists():path.write_text(text)
        files[name]={'path':str(path.relative_to(ROOT)),'sha256':sha256(path),'count':len(rows)}
    value={'schema':'gridpath.test_7x7.v1','recipe':cfg,'sources':current,'files':files,
           'sampling_seconds':time.perf_counter()-begin,'gpu_calls':0,'training_records':0,'calibration_records':0}
    write_json(MANIFEST,value);return value

def load(split):
    if split not in SPLITS:raise ValueError('未知7×7测试分区')
    m=build();return {k:read_rows(ROOT/v['path']) for k,v in m['files'].items() if k.startswith(split+'_')}

def statistics_for(rows):
    distances=[r['shortest_distance'] for r in rows];n=len(rows)
    return {'count':n,'mean_shortest_distance':statistics.mean(distances),'min_shortest_distance':min(distances),
            'max_shortest_distance':max(distances),'shortest_distance_counts':dict(Counter(distances)),
            'mean_obstacle_count':statistics.mean(len(r['obstacles']) for r in rows),
            'mean_obstacle_density':statistics.mean(len(r['obstacles'])/49 for r in rows),
            'entity_on_new_row_or_column':sum(any(6 in p for p in [r['start'],r['goal'],*r['obstacles']]) for r in rows),
            'reference_visits_new_row_or_column':sum(any(6 in p for p in shortest_path(grid_from_record(r)).positions) for r in rows)}

def audit():
    build();panels={};paired={}
    main=read_json(ROOT/'manifests/dataset.json')
    oldids=set();oldenv=set()
    for item in main['files'].values():
        if item['path'].endswith('_records.jsonl'):continue
        for r in read_rows(ROOT/item['path']):oldids.add(r['sample_id']);oldenv.add(r['environment_id'])
    for split in SPLITS:
        d=load(split);G,C,R,S=(d[split+'_'+k] for k in ('generate','verify','repair_seeds','samples'))
        assert (len(G),len(C),len(R),len(S))==(60,140,80,200)
        assert len({r['sample_id'] for r in S})==len({r['environment_id'] for r in S})==200
        assert not {r['sample_id'] for r in S}&oldids and not {r['environment_id'] for r in S}&oldenv
        assert R==[r for r in C if not r['is_valid']]
        assert Counter(r['is_valid'] for r in C)=={True:60,False:80}
        assert Counter(r['error_reason'] for r in R)=={e.value:20 for e in ErrorReason}
        assert Counter(r['error_reason'] for r in R if r['unchecked_endpoint_is_goal'])=={e.value:10 for e in ErrorReason if e!=ErrorReason.GOAL_NOT_REACHED}
        assert sum(len(r['candidate_plan'])>r['shortest_distance'] for r in C if r['is_valid'])==24
        for row in S:
            grid=grid_from_record(row);assert (grid.rows,grid.cols)==(7,7)
            ref=shortest_path(grid);assert ref.distance==row['shortest_distance']==len(row['reference_plan'])
            if row['task']=='GENERATE':continue
            assert execute(grid,row['candidate_plan']).verification_label==row['target_text']
            assert row['trace_labels']==trace_labels(grid,row['candidate_plan'])
            if row['is_valid']:continue
            events=[event_from_dict(x) for x in row['error_events']]
            assert len(events)==(1 if split=='test_single' else 2) and len({e.index for e in events})==len(events)
            assert list(apply_events(row['base_plan'],events))==row['candidate_plan']
            for event in events:
                single=apply_events(row['base_plan'],[event]);assert not execute(grid,single).success
                if len(events)==2:assert list(single)!=row['candidate_plan'] and event.kind!='truncate'
        assert len(d[split+'_records'])==820
        invalid=[r for r in C if not r['is_valid']]
        panels[split]={'G':statistics_for(G),'C':statistics_for(C),'invalid_count':80,'hard_count':30,
                       'first_error_types':dict(Counter(r['error_reason'] for r in invalid)),
                       'event_types':dict(Counter(e['kind'] for r in invalid for e in r['error_events'])),
                       'contains_jump':sum('jump' in r['candidate_plan'] for r in invalid)}
        paired[split]={r['paired_id']:r for r in S}
    a,b=(paired[s] for s in SPLITS);assert a.keys()==b.keys()
    for key,row in a.items():
        other=b[key];assert row['environment_id']==other['environment_id'] and row['reference_plan']==other['reference_plan']
        if row['task']=='GENERATE' or row.get('is_valid'):assert row.get('candidate_plan')==other.get('candidate_plan')
    value={'status':'passed','independent_records_per_split':200,'paired_environments':200,'panels':panels,
           'new_training_records':0,'new_calibration_records':0,'gpu_calls':0}
    write_json(ROOT/'manifests/test_7x7/data_audit.json',value);return value
