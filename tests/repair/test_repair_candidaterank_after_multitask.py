"""三候选流程、神经选择隔离、原路径保护与同预算消融的CPU回归。"""
from copy import deepcopy
import pytest
import torch
from gridpath.inference import Prediction
from gridpath.repair_candidaterank_after_multitask_v3.selection import choose,valid_score
from gridpath.repair_candidaterank_after_multitask_v3 import experiment as ex


class Tokenizer:
    pad_token_id=0
    eos_token_id=1
    unk_token_id=2
    all_special_ids=[0,1,2]
    words={'up':(10,11),'down':(10,12),'left':(13,),'right':(14,15)}
    def encode(self,text,add_special_tokens=False):return [i for w in text.split() for i in self.words[w]]
    def decode(self,tokens,**kwargs):
        result=[];tokens=list(tokens)
        while tokens:
            for w,ids in self.words.items():
                if tokens[:len(ids)]==list(ids):result.append(w);tokens=tokens[len(ids):];break
            else:return '<bad>'
        return ' '.join(result)
    def __call__(self,text,**kwargs):
        from transformers import BatchEncoding
        return BatchEncoding({'input_ids':torch.tensor([[4,1]]),'attention_mask':torch.ones(1,2,dtype=torch.long)})


def verification(valid,score):
    return dict(prediction={'text':'valid' if valid else 'invalid | step=1 | reason=obstacle_collision','generated_tokens':0,'failure':None},
        effective_label='valid' if valid else 'invalid | step=1 | reason=obstacle_collision',
        detail={'probabilities':[[score,1-score,0,0,0,0],[score,1-score,0,0,0,0],[0,0,0,0,score,1-score]]})


def candidate(i,valid,score):return dict(index=i,prediction={'text':'right','failure':None,'generated_tokens':2},verification=verification(valid,score))


def test_original_strict_tie_and_predicted_valid_acceptance():
    original=verification(False,.4)
    assert choose([candidate(0,True,.4)],original,True) is None
    assert choose([candidate(0,False,.9)],original,True) is None
    assert choose([candidate(0,True,.5)],original,True)==0
    assert choose([candidate(0,False,.8),candidate(1,True,.5)],original,False)==1
    assert choose([candidate(0,True,.5),candidate(1,True,.5)],original,False)==0
    with pytest.raises(ValueError):choose([{**candidate(0,True,.5),'success':True}],original,True)


def test_bad_model_evidence_preserves_original():
    failed=verification(False,.4);failed['prediction']['failure']='test_interface'
    assert valid_score(failed) is None
    assert choose([candidate(0,True,.9)],failed,True) is None
    assert choose([],verification(True,.9),False) is None


def sources():
    from test_repair_first_action_experiment import example
    from gridpath.repair_first_action_v3.experiment import build_case
    row,source=example()
    source['self_verification']['prediction']={'text':source['self_verification']['effective_label'],'generated_tokens':0,'failure':None}
    source['self_verification']['detail']={'probabilities':[[.1,.8,.05,.05,0,0],[.8,.1,.05,.05,0,0],[0,0,0,0,1,0]]}
    old=build_case(row,source,lambda *a,**k:Prediction('down right',3))
    return row,old


def predict(prompt,**kwargs):
    if kwargs['forbidden_first']=='right':return [Prediction('down right',3),Prediction('down down right up',5),Prediction('down right down up',5)]
    return [Prediction('right down',3),Prediction('down right',3),Prediction('down down right up',5)]


def verify(grid,text):
    # 有意令模型最相信真实碰撞路径，检验神经排序未偷看评分。
    v=verification(True,.95 if text=='right down' else .8)
    return Prediction(**v['prediction']),v['detail']


def test_fixed_task_selector_never_reads_coverage_truth():
    row,source=sources();case=ex.build_case(row,source,predict,verify)
    assert len(case['pools'])==4 and len(case['outcomes'])==4
    assert not case['outcomes']['self_grammar']['success']
    assert case['outcomes']['self_grammar']['detail']['selector']=='model_keep'
    assert case['pools']['self_grammar']['coverage_success']
    assert len(case['pools']['self_grammar']['candidates'])==3
    assert case['outcomes']['self_grammar']['detail']['selected_index']==0
    assert case['pools']['self_grammar']['candidates'][1]['success']


def test_full_report_without_selection_lock_and_cpu_replay(tmp_path,monkeypatch):
    from gridpath.training_config import write_json,read_json
    row,source=sources();row2={**row,'sample_id':'two','task':'REPAIR'}
    old2=deepcopy(source);old2['sample_id']='two'
    cases=[ex.build_case(r,c,predict,verify) for r,c in [(row,source),(row2,old2)]]
    inherited={'panels':{p:{'verification':{'self':{}}} for p in ('generated','controlled_repair')},
        'fixed_verification':{},'verification_all_candidates':{},'real_collision_verification':{}}
    cfg={'max_plan_actions':72};binding={'fingerprint':'fixture'}
    monkeypatch.setattr(ex,'RESULTS',tmp_path)
    monkeypatch.setattr(ex,'inputs',lambda model,split:(cfg,binding,None,[row],[row2],{'one':source,'two':old2},inherited))
    dest=tmp_path/'t5_base/dev';write_json(dest/'binding.json',binding)
    for c in cases:write_json(dest/'cases'/(c['sample_id']+'.json'),c)
    write_json(dest/'summary.json',ex.report_for('t5_base','dev',cfg,binding,[row],[row2],cases,inherited))
    assert ex.review('t5_base','dev')['status']=='passed'
    assert not (tmp_path/'t5_base/development_lock.json').exists()
    assert cases[1]['outcomes']['self_grammar']['detail']['selector']=='model'
    ex.summarize(['t5_base'],'dev')
    for name in ('metrics','verification','by_error','candidate_verification','pool_diagnostics'):
        assert (tmp_path/f'{name}_dev.csv').exists()


def test_three_beams_real_tiny_t5_cache(tmp_path):
    from transformers import T5Config,T5ForConditionalGeneration
    from gridpath.repair_candidaterank_after_multitask_v3.predictor import RepairPredictor
    previous=torch.get_num_threads();torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        model=T5ForConditionalGeneration(T5Config(vocab_size=32,d_model=8,d_ff=16,d_kv=4,num_layers=1,num_heads=2,dropout_rate=0.,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)).eval()
        p=RepairPredictor(model,Tokenizer(),'fixture',tmp_path,target_tokens=16)
        result=p('fixture',constrained=True,max_actions=3)
        assert len(result)==3 and all(x.failure is None for x in result)
        assert p('fixture',constrained=True,max_actions=3)==result
        assert p.calls==1 and p.hits==1
    finally:torch.set_num_threads(previous)


def test_task_routing_and_no_removed_options():
    from gridpath.repair_candidaterank_after_multitask_v3 import STRATEGIES,selector_for
    assert STRATEGIES==('grammar','hard')
    assert selector_for('GENERATE')=='model_keep'
    assert selector_for('REPAIR')=='model'
    assert ex.recipe()['selection']=='fixed_by_task_no_tuning'
    assert not hasattr(ex,'freeze')


def test_valid_feedback_skips_both_pools_without_calls():
    row,source=sources()
    source['self_verification']=verification(True,.9)
    source['executor_feedback']='valid'
    def no_model(*a,**k):raise AssertionError('valid反馈不能偷偷增加调用')
    case=ex.build_case(row,source,no_model,no_model)
    assert all(not p['candidates'] and p['request'] is None for p in case['pools'].values())
    assert len(case['outcomes'])==4
