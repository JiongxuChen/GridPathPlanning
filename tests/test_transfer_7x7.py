"""尺寸迁移的输入边界、冻结参数、旧尺寸等价与200条完整分母。"""
from copy import deepcopy
import re
from pathlib import Path
import pytest
import torch
from transformers import T5Config
from baseline.common.types import Grid
from baseline.common.inference import Prediction
from baseline.common.data_schema import grid_from_record
from test_7x7.data import load,audit
from baseline.evaluation import evaluate_with_predictors
from improve_verify.tracker_components.model import TrackerVerifier
from improve_verify.tracker_components.features import feature as original_feature,collate
from improve_verify.coordinate_heads.model import MultitaskVerifier
from test_7x7.verifier import TransferTrackerVerifier,feature,Verifier,decode_saved
from test_7x7.reporting import verification_report_for

class Tokenizer:
    pad_token_id=0
    def __call__(self,text,**_):
        return {'input_ids':[30 if t=='<extra_id_0>' else 31 if t=='<extra_id_1>' else 5 for t in re.findall(r'<extra_id_\d+>|\S+',text)]+[1]}
    def convert_tokens_to_ids(self,t):return 30 if t=='<extra_id_0>' else 31

@pytest.fixture(autouse=True)
def one_cpu_thread():
    n=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)

def config():return T5Config(vocab_size=64,d_model=16,d_ff=32,d_kv=8,num_layers=1,num_heads=2,dropout_rate=0.,pad_token_id=0,decoder_start_token_id=0)

@pytest.mark.parametrize('role',['generate','verify'])
def test_imported_checkpoint_uses_current_evaluation_protocol(tmp_path,monkeypatch,role):
    from test_7x7 import config as tc
    from baseline.common.training_config import write_json
    from baseline.verifiers import prompt
    original={'method':'v2','max_plan_actions':72}
    write_json(tmp_path/'checkpoint.json',{'files':{'weights':'unchanged'}})
    monkeypatch.setattr(tc.baseline,'completed_model',lambda *a:(original,tmp_path,{'fingerprint':'original'}))
    cfg,path,identity=tc.model_source('t5_base',role)
    assert cfg['method']=='v3' and original['method']=='v2'
    assert path==tmp_path and identity['fingerprint']=='original'
    row=load('test_single')['test_single_verify'][0]
    assert prompt(cfg['method'],grid_from_record(row),row['candidate_plan'])

def test_frozen_paired_data_and_new_coordinate_coverage():
    result=audit()
    assert result['independent_records_per_split']==200 and result['paired_environments']==200
    assert all(p['G']['reference_visits_new_row_or_column']>0 for p in result['panels'].values())
    assert result['new_training_records']==result['new_calibration_records']==0

def test_coordinate_accuracy_counts_each_position_once():
    from test_7x7.reporting import coordinate_metrics
    row={'start':[6,5],'candidate_plan':['right','right'],'trace_labels':[0,2,-100]}
    records=[{'row':row}]
    cases=[{'detail':{'coordinate_predictions':[[6,6],[6,7]],
                     'continuous_coordinate_predictions':[[6.,6.],[6.,7.]]}}]
    result=coordinate_metrics(records,cases)
    assert result['supervised_positions']==2
    assert result['row_correct']==result['col_correct']==result['pair_correct']==2
    assert result['row_accuracy']==result['col_accuracy']==result['pair_accuracy']==1.
    assert result['outside_frozen_auxiliary_bins']==1
    cases[0]['detail']['coordinate_predictions'][1]=[5,7]
    result=coordinate_metrics(records,cases)
    assert result['row_accuracy']==result['pair_accuracy']==.5
    assert result['col_accuracy']==1.

def test_saved_metric_refresh_is_idempotent_and_rejects_unknown_changes(tmp_path,monkeypatch):
    from test_7x7 import maintenance as m
    from baseline.common.training_config import write_json,read_json
    monkeypatch.setattr(m,'ROOT',tmp_path)
    monkeypatch.setattr(m,'VARIANTS',['main'])
    monkeypatch.setattr(m.runtime,'directory',lambda stage,*args:tmp_path/stage)
    monkeypatch.setattr(m.runtime,'verification_rows',lambda *a:([{'row':{'sample_id':'a'}}],{}))
    coordinate={'C140':{'row_correct':1,'col_correct':2,'row_accuracy':.5,'col_accuracy':1.,'pair_accuracy':.5}}
    expected={'coordinate_diagnostics':coordinate,'state_diagnostics':coordinate}
    monkeypatch.setattr(m.reporting,'verification_report_for',lambda *a:expected)
    original={'fingerprint':'f','case_files':{}}
    for key in expected:
        original[key]=deepcopy(coordinate)
        for field in ('row_correct','col_correct','row_accuracy','col_accuracy'):original[key]['C140'][field]*=2
    write_json(tmp_path/'verify/binding.json',{'fingerprint':'f'})
    write_json(tmp_path/'verify/summary.json',original)
    write_json(tmp_path/'verify/cases/a.json',{'prediction':{'text':'unchanged'}})
    assert m.refresh_metrics(['stub'],['test_single'],'size_aware')['changed_summaries']==1
    result=read_json(tmp_path/'verify/summary.json')
    assert result['coordinate_diagnostics']==result['state_diagnostics']==coordinate
    assert m.refresh_metrics(['stub'],['test_single'],'size_aware')['status']=='already_current'
    result['coordinate_diagnostics']['C140']['row_correct']=99
    write_json(tmp_path/'verify/summary.json',result)
    with pytest.raises(ValueError,match='非预期差异'):m.refresh_metrics(['stub'],['test_single'],'size_aware')

def test_6x6_adapter_is_bitwise_identical_without_changing_parameters():
    cfg=config();original=TrackerVerifier(deepcopy(cfg)).eval();adapter=TransferTrackerVerifier(deepcopy(cfg)).eval()
    adapter.load_state_dict(original.state_dict(),strict=True)
    grid=Grid(6,6,frozenset({(1,1)}),(0,0),(5,5));tok=Tokenizer();candidate=['right','down','jump']
    old=original_feature(tok,grid,candidate,2048);new=feature(tok,grid,candidate,2048)
    assert {k:v for k,v in new.items() if k!='extent'}==old
    inputs,_,_=collate([old],0,'cpu');extended={**inputs,'grid_extent':torch.tensor([[5.,5.]])}
    before={k:v.clone() for k,v in adapter.state_dict().items()}
    with torch.no_grad():a=original(**inputs);b=adapter(**extended)
    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    assert all(torch.equal(v,adapter.state_dict()[k]) for k,v in before.items())

def test_7x7_only_boundary_context_changes_fixed_coordinate_units():
    model=TransferTrackerVerifier(config()).eval();tok=Tokenizer()
    grid=Grid(7,7,frozenset({(2,2)}),(6,5),(6,6));f=feature(tok,grid,['right','right'],2048)
    inputs,_,_=collate([f],0,'cpu');inputs['grid_extent']=torch.tensor([[6.,6.]])
    assert torch.allclose(inputs['start'],torch.tensor([[6/5,1.]]))
    with torch.no_grad():
        model.transfer_geometry='fixed6_boundary';old=model(**inputs)
        model.transfer_geometry='size_aware';new=model(**inputs)
    assert torch.equal(new['states'],old['states'])
    assert torch.equal(new['logits'][:,:,[0,1,3,4,5]],old['logits'][:,:,[0,1,3,4,5]])
    assert new['row_logits'].shape[-1]==8  # 冻结头不增加随机的第9个神经元。
    state=new['states']/5;r,c=state.unbind(-1)
    expected=model.classifier.boundary(torch.stack((r,1.2-r,c,1.2-c),-1).unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(new['boundary_side_logits'],expected)

def test_transfer_prediction_never_calls_executor_or_constructs_labels(monkeypatch):
    import baseline.common.executor as executor
    def forbidden(*a,**k):raise AssertionError('预测不得执行真实路径')
    monkeypatch.setattr(executor,'execute',forbidden)
    grid=Grid(7,7,frozenset({(6,4)}),(6,5),(6,6))
    cfg={'max_plan_actions':72,'verify_source_tokens':2048,'precision':'fp32'}
    for name,model in [('tracker',TransferTrackerVerifier(config())),('no_tracker',MultitaskVerifier(config()))]:
        p,d=Verifier(model,Tokenizer(),cfg,name)(grid,['right'])
        assert p.failure is None and len(d['probabilities'])==2
        assert d['executor_used'] is False and d['computed_state_in_input'] is False
        assert d['grid_extent']==[6,6] and d['auxiliary_coordinate_bins']==list(range(-1,7))
    assert not any('label' in k for k in feature(Tokenizer(),grid,['right'],2048))

def test_all_baseline_routes_keep_full_7x7_denominators(tmp_path):
    d=load('test_single');cfg={'method':'v3','max_plan_actions':72}
    def g(_):return Prediction('up',1)
    def v(grid,candidate):return Prediction('valid',1),{'verifier_kind':'plain_seq2seq','executor_used':False,'raw_output':'valid'}
    report=evaluate_with_predictors('stub',cfg,d,'test_single',g,v,tmp_path,{'fingerprint':'cpu'})
    assert report['record_budget']['independent_samples']==200
    assert report['record_budget']['planned_records']==820
    for panel,denominator in [('generated',60),('controlled_repair',80)]:
        assert report['panels'][panel]['count']==denominator
        for feedback in ('self','executor'):
            for method in ('prompt','prefix'):
                m=report['panels'][panel]['feedback_routes'][feedback]['repairs'][method]
                assert m['count']==denominator
                if panel=='controlled_repair':assert m['original_invalid_count']==80

def test_verification_failures_are_counted_not_dropped():
    d=load('test_single');records=[];cases=[]
    for row in d['test_single_verify']:
        records.append({'panel':'C140','row':row});cases.append({'prediction':{'text':'','failure':'source_limit'},'detail':{}})
    # 原G题目作为合法参考候选构造该软件测试，不用于正式模型评价。
    from baseline.records.data import canonical_row
    for row in d['test_single_generate']:
        r=canonical_row({**row,'task':'VERIFY','candidate_plan':row['reference_plan']})
        records.append({'panel':'G60','row':r});cases.append({'prediction':{'text':'','failure':'source_limit'},'detail':{}})
    report=verification_report_for('stub','test_single','main','size_aware',records,cases)
    assert report['panels']['C140']['count']==140
    assert report['panels']['C140']['interface_failure_count']==140
    assert report['panels']['C140']['invalid_count']==80
    assert report['panels']['C140']['joint_diagnosis_count']==0
    assert report['coordinate_diagnostics']['C140']['outside_frozen_auxiliary_bins']>0


def test_existing_checkpoint_shapes_load_into_size_adapter(tmp_path):
    model=TrackerVerifier(config()).eval();model.save_pretrained(tmp_path,safe_serialization=False)
    transfer=TransferTrackerVerifier.from_pretrained(tmp_path,local_files_only=True).eval()
    assert model.state_dict().keys()==transfer.state_dict().keys()
    assert all(torch.equal(v,transfer.state_dict()[k]) for k,v in model.state_dict().items())


def test_full_saved_protocol_replays_all_four_verifiers_and_three_repair_budgets(tmp_path,monkeypatch):
    from dataclasses import asdict
    from baseline.common.training_config import digest,write_json,read_json
    from baseline.records.data import canonical_row
    from baseline.planning.protocol import aggregate
    from test_7x7 import config as tc,runtime as run
    from improve_repair.iterative_repair import experiment as repair
    monkeypatch.setattr(tc,'RESULTS',tmp_path)
    cfg={'method':'v3','max_plan_actions':72}
    def binding(*args,**kwargs):return {'fingerprint':digest([args,kwargs])}
    monkeypatch.setattr(tc,'binding',binding)
    monkeypatch.setattr(tc,'model_source',lambda *a:(cfg,tmp_path,{'fingerprint':'frozen6'}))
    monkeypatch.setattr(tc,'calibration_for',lambda *a:([0.]*4,{'fingerprint':'dev6'}))
    split='test_single';d=load(split)
    def g(_):return Prediction('up',1)
    def v(grid,candidate):return Prediction('valid',1),{'verifier_kind':'plain_seq2seq','executor_used':False,'raw_output':'valid'}
    dest=run.directory('baseline','stub',split);b=binding('baseline','stub',split)
    tc.frozen(dest/'binding.json',b)
    report=evaluate_with_predictors('stub',cfg,d,split,g,v,dest,b)
    cases=[read_json(p) for p in (dest/'cases').glob('*.json')]
    from test_7x7.reporting import path_strata
    report['transfer_strata']=path_strata(d[split+'_generate'],d[split+'_repair_seeds'],cases,cfg)
    run.finalize(dest,b,report)
    assert run.review('baseline','stub',split)['status']=='passed'
    def scores(grid,candidate):
        n=len(candidate.split()) if isinstance(candidate,str) else len(candidate)
        probs=[[.1,.8,.05,.05,0.,0.]]+[[.8,.1,.05,.05,0.,0.] for _ in range(max(0,n-1))]+[[0.,0.,0.,0.,.8,.2]] if n else [[0.,0.,0.,0.,.8,.2]]
        tags=[1]+[0]*max(0,n-1)+[4] if n else [4]
        return Prediction(aggregate(tags,n),0),{'tags':tags,'raw_probabilities':probs,'probabilities':probs,'executor_used':False}
    def raw(model,split,network,geometry,*_):
        records,inputs=run.verification_rows(model,split);b=binding('verify',model,split,geometry,network,inputs)
        dest=run.directory('verify_raw',model,split,geometry,network);tc.frozen(dest/'binding.json',b);saved={}
        for item in records:
            row=item['row'];p,detail=scores(grid_from_record(row),row['candidate_plan'])
            c={'fingerprint':b['fingerprint'],'row_digest':digest(row),'sample_id':row['sample_id'],'panel':item['panel'],'prediction':asdict(p),'detail':detail}
            saved[row['sample_id']]=c;write_json(dest/'cases'/(row['sample_id']+'.json'),c)
        run.finalize(dest,b,{'count':200,'network':network})
        return records,saved,b
    monkeypatch.setattr(run,'run_raw',raw)
    assert len(run.verify('stub',split))==4
    for variant in ('main','no_tracker','no_calibration','no_tracker_no_calibration'):
        assert run.review('verify','stub',split,variant=variant)['status']=='passed'
    def predict(prompt,**options):
        actions=[a for a in ('up','down','left','right') if a!=options.get('forbidden_first')]
        return [Prediction(actions[i%len(actions)],1) for i in range(options['num_candidates'])]
    for variant in ('single3','single6','iterative3'):
        G,R,originals,source,b=run.repair_inputs('stub',split,'size_aware',variant)
        dest=run.directory('repair','stub',split,'size_aware',variant);tc.frozen(dest/'binding.json',b);cases=[]
        for row in G+R:
            c=repair.build_case(row,originals[row['sample_id']],variant,predict,scores);c['test_binding']=b['fingerprint']
            write_json(dest/'cases'/(row['sample_id']+'.json'),c);cases.append(c)
        report=repair.report_for('stub',split,variant,cfg,b,G,R,cases,source)
        report['checkpoint_policy']='frozen_6x6_G_and_pathwise_main_no_7x7_fit';report['geometry']='size_aware'
        report['transfer_strata']=path_strata(G,R,cases,cfg);run.finalize(dest,b,report)
        assert run.review('repair','stub',split,variant=variant)['status']=='passed'

    from test_7x7 import reporting
    monkeypatch.setattr(reporting,'ROOT',tmp_path)
    summary=reporting.summarize(['stub'],['stub'],['test_single'])
    assert summary['completed_for_requested'] is True and summary['requested_expected_groups']==8
    assert (tmp_path/'candidate_verification.csv').exists() and (tmp_path/'strata.csv').exists()
    assert (tmp_path/'paired_budgets.csv').exists()
