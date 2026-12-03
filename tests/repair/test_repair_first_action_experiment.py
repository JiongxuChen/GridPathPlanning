"""修复评价接口回归：固定反馈、单调用、完整分母、序列化与消融比较。"""
import json
from dataclasses import asdict
from gridpath.repair_first_action_v3.experiment import build_case, report_for
from gridpath.inference import Prediction, score_path
from gridpath.training_config import digest
from gridpath.baselines.feedback import repair_from_self
from gridpath.evaluation import repair_once
from gridpath.data_schema import grid_from_record


def example(valid=False):
    row=dict(sample_id='one',task='GENERATE',grid_size=[3,3],start=[0,0],goal=[1,1],
        obstacles=[[0,1]],reference_plan=['down','right'],shortest_distance=2)
    grid=grid_from_record(row)
    initial=Prediction('down right' if valid else 'right down',3)
    result,scoring=score_path(row,initial,72)
    label=scoring['execution']['verification_label']
    outcomes={}
    for source in ('self','executor'):
        for variant in ('prompt','prefix'):
            call=lambda text:Prediction('down right',3)
            final,detail=(repair_from_self(grid,initial,label,variant,call) if source=='self'
                else repair_once(grid,initial,variant,call))
            r,s=score_path(row,final,72)
            outcomes[source+'_'+variant]=dict(prediction=asdict(final),detail=detail,scoring=s,success=r.success,feasible=r.feasible)
    c=dict(sample_id='one',row_digest=digest(row),initial=asdict(initial),initial_success=result.success,
        initial_scoring=scoring,executor_feedback=label,
        self_verification={'effective_label':label},outcomes=outcomes)
    return row,json.loads(json.dumps(c))


def test_fixed_feedback_single_call_and_json_replay():
    row,source=example()
    calls=[]
    def predict(prompt,**kwargs):
        calls.append((prompt,kwargs))
        return Prediction('down right',3)
    case=build_case(row,source,predict)
    assert len(calls)==4
    assert calls[0][0]==calls[1][0]==calls[2][0]==calls[3][0]
    assert [k['forbidden_first'] for _,k in calls]==[None,'right',None,'right']
    assert case==json.loads(json.dumps(case))
    assert case['outcomes']['self_prefix']==source['outcomes']['self_prefix']
    assert case['self_verification']==source['self_verification']
    assert all(v['success'] for v in case['outcomes'].values())


def test_valid_feedback_skips_all_new_calls_and_keeps_full_denominator():
    row,source=example(True)
    def forbidden(*a,**k):raise AssertionError('valid不得触发修复调用')
    case=build_case(row,source,forbidden)
    inherited=dict(panels={k:dict(verification={}) for k in ('generated','controlled_repair')},
        fixed_verification={},verification_all_candidates={},real_collision_verification={})
    report=report_for('t5_base','dev',{'max_plan_actions':72},{'fingerprint':'fixture'},[row],[],[case],inherited)
    for route in report['panels']['generated']['feedback_routes'].values():
        for v in route['repairs'].values():
            assert v['success_rate']==1
            assert v['valid_destruction_count']==0
            assert v['logical_repair_model_calls']==0
    assert report['panels']['generated']['paired_comparisons']['self']['avoid_vs_grammar']['net_success_gain']==0
