"""pathwise后修复：三配置、七类CSV、最终选择及第一轮精确重放。"""
from copy import deepcopy
import pytest
from gridpath.repair_iterative_after_multitask_pathwise_v3 import experiment as ex
from gridpath.inference import Prediction
from gridpath.training_config import write_json,read_json
from test_repair_candidaterank_after_multitask import sources as previous_sources, verification

def sources():
    row,case=previous_sources()
    for feedback in ('self','executor'):
        case['outcomes'][feedback+'_hard']=case['outcomes'][feedback+'_avoid']
    return row,case


def predictors():
    def predict(prompt,**kwargs):
        text='right down' if kwargs.get('forbidden_first')=='down' else 'down right'
        return [Prediction(text,3) for _ in range(kwargs['num_candidates'])]
    def verify(grid,text):
        result=verification(False,.4)
        return Prediction(**result['prediction']),result['detail']
    return predict,verify


@pytest.mark.parametrize('variant',['single3','single6','iterative3'])
def test_case_report_exports_and_cpu_replay(tmp_path,monkeypatch,variant):
    row,source=sources();row2={**row,'sample_id':'two','task':'REPAIR'}
    source2=deepcopy(source);source2['sample_id']='two'
    predict,verify=predictors()
    cases=[ex.build_case(r,c,variant,predict,verify) for r,c in [(row,source),(row2,source2)]]
    for case in cases:
        assert len(case['routes'])==4
        assert all(len(r['candidates'])<=6 for r in case['routes'].values())
    inherited=dict(panels={p:{'verification':{'self':{}}} for p in ('generated','controlled_repair')},
                   fixed_verification={},verification_all_candidates={},real_collision_verification={})
    cfg={'max_plan_actions':72};binding={'fingerprint':'fixture'}
    monkeypatch.setattr(ex,'RESULTS',tmp_path)
    monkeypatch.setattr(ex,'inputs',lambda model,split,variant:(cfg,binding,None,[row],[row2],{'one':source,'two':source2},inherited))
    dest=ex.directory('t5_base','dev',variant);write_json(dest/'binding.json',binding)
    for case in cases:write_json(dest/'cases'/(case['sample_id']+'.json'),case)
    report=ex.report_for('t5_base','dev',variant,cfg,binding,[row],[row2],cases,inherited)
    write_json(dest/'summary.json',report)
    assert ex.review('t5_base','dev',variant)['status']=='passed'
    assert ex.summarize(['t5_base'],'dev',[variant])['complete_for_requested']
    for name in ['metrics','verification','by_error','candidate_verification','pool_diagnostics','rounds','costs']:
        assert (tmp_path/f'{name}_dev.csv').exists()
    saved=read_json(dest/'cases'/(row['sample_id']+'.json'))
    saved['routes']['self_hard']['stop_reason']='tampered'
    write_json(dest/'cases'/(row['sample_id']+'.json'),saved)
    with pytest.raises(ValueError,match='重放不同'):ex.review('t5_base','dev',variant)


def test_full_variant_comparison_uses_sample_ids(tmp_path,monkeypatch):
    row,source=sources();row2={**row,'sample_id':'two','task':'REPAIR'}
    source2=deepcopy(source);source2['sample_id']='two'
    inherited=dict(panels={p:{'verification':{}} for p in ('generated','controlled_repair')},
                   fixed_verification={},verification_all_candidates={},real_collision_verification={})
    monkeypatch.setattr(ex,'RESULTS',tmp_path)
    cfg={'max_plan_actions':72};binding={'fingerprint':'fixture'}
    monkeypatch.setattr(ex,'inputs',lambda *a:(cfg,binding,None,[row],[row2],{},inherited))
    predict,verify=predictors()
    for variant in ex.VARIANTS:
        dest=ex.directory('t5_base','dev',variant)
        cases=[ex.build_case(r,c,variant,predict,verify) for r,c in [(row,source),(row2,source2)]]
        for c in cases:write_json(dest/'cases'/(c['sample_id']+'.json'),c)
        write_json(dest/'summary.json',ex.report_for('t5_base','dev',variant,cfg,binding,[row],[row2],cases,inherited))
    assert ex.summarize(['t5_base'],'dev',list(ex.VARIANTS))['full_three_variant_comparison']
    assert read_json(tmp_path/'summary_dev.json')['iterative3_vs_single6']
    assert read_json(tmp_path/'summary_dev.json')['single6_vs_single3']
    assert read_json(tmp_path/'summary_dev.json')['iterative3_vs_single3']


def test_cpu_import_single3_exact_first_round_and_no_model(tmp_path,monkeypatch):
    row,source=sources();row2={**row,'sample_id':'two','task':'REPAIR'}
    source2=deepcopy(source);source2['sample_id']='two'
    inherited=dict(panels={p:{'verification':{}} for p in ('generated','controlled_repair')},
                   fixed_verification={},verification_all_candidates={},real_collision_verification={})
    cfg={'max_plan_actions':72};binding={'fingerprint':'fixture'}
    monkeypatch.setattr(ex,'ROOT',tmp_path)
    monkeypatch.setattr(ex,'RESULTS',tmp_path/'results')
    monkeypatch.setattr(ex,'inputs',lambda *a:(cfg,binding,None,[row],[row2],{'one':source,'two':source2},inherited))
    predict,verify=predictors();variant='iterative3';dest=ex.directory('t5_base','dev',variant)
    cases=[ex.build_case(r,c,variant,predict,verify) for r,c in [(row,source),(row2,source2)]]
    write_json(dest/'binding.json',binding)
    for c in cases:write_json(dest/'cases'/(c['sample_id']+'.json'),c)
    write_json(dest/'summary.json',ex.report_for('t5_base','dev',variant,cfg,binding,[row],[row2],cases,inherited))
    ex.review('t5_base','dev',variant)
    assert ex.import_single3('t5_base','dev')['status']=='passed'
    path=ex.directory('t5_base','dev','single3')
    assert read_json(path/'import_provenance.json')['exact_first_round_predictions']
    assert read_json(path/'summary.json')['performance']['gpu_cost_measured'] is False
    assert read_json(path/'summary.json')['max_proposed_candidate_slots']==1680
    for c in cases:
        imported=read_json(path/'cases'/(c['sample_id']+'.json'))
        for key,route in c['routes'].items():
            assert imported['outcomes'][key]['prediction']==route['rounds'][0]['final_prediction']
