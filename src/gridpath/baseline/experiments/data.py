"""当前任务的序列化、逐步标签与冻结构造输入。"""
from pathlib import Path
from ..training_config import ROOT,read_json,read_rows,digest
from ..data_schema import grid_from_record,grid_to_dict,layout_id,environment_id
from ..bfs import shortest_path
from ..executor import execute
from ..prompts import render_generation
from ..task_prompts import render_verification
from ..planning.events import apply_events,goal_endpoint
from ..planning.protocol import TAGS
MANIFEST=ROOT/'manifests/dataset_v3.json'
BRANCHES=('self_prompt','self_prefix','executor_prompt','executor_prefix')

def trace_labels(grid,candidate):
    result=execute(grid,candidate);labels=[-100]*(len(result.actions)+1)
    for step in result.full_trace:
        labels[step.step-1]=TAGS.index(step.error_reason.value) if step.error_reason else 0
    if result.success:labels[-1]=TAGS.index('valid_end')
    return labels


def canonical_row(row,split=None):
    row={**row,'version':'gridpath.task.v2','split':split or row['split']}
    grid=grid_from_record(row)
    if row['task']=='GENERATE':
        row.update(input_text=render_generation(grid),target_text=' '.join(row['reference_plan']))
    else:
        truth=execute(grid,row['candidate_plan'])
        row.update(input_text=render_verification(grid,row['candidate_plan']),target_text=truth.verification_label,
            verification_label=truth.verification_label,is_valid=truth.success,
            error_reason=truth.error_reason.value if truth.error_reason else None,
            trace_labels=trace_labels(grid,row['candidate_plan']))
    return row


def new_row(grid,split,task,candidate=None,events=(),positive_event=None):
    ref=shortest_path(grid)
    row={'split':split,'task':task,**grid_to_dict(grid),'layout_id':layout_id(grid),
         'environment_id':environment_id(grid),'reference_plan':list(ref.actions),'shortest_distance':ref.distance}
    row['paired_id']='pair_'+digest([task,row['environment_id']])[:24]
    if candidate is not None:
        row.update(base_plan=list(ref.actions),candidate_plan=list(candidate),error_events=[e.to_dict() for e in events],
            atomic_error_count=len(events),primitive_token_edits=sum(e.primitive_token_edits for e in events),
            single_counterfactual_candidates=[list(apply_events(ref.actions,[e])) for e in events],
            positive_construction=positive_event.to_dict() if positive_event else None,
            unchecked_endpoint_is_goal=goal_endpoint(grid,candidate))
    row['sample_id']='sample_'+digest([split,task,row['environment_id'],candidate])[:24]
    return canonical_row(row)


def construction_inputs():
    names=('train_generate','train_verify','dev_generate','test_id_generate','test_ood_generate')
    return {name:read_rows(ROOT/f'data/v3/shared/{name}.jsonl') for name in names}

def load(names=None):
    from ..baseline_v3.data import load as current
    return current(names)
