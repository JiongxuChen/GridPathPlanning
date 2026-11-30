"""集合融合的输入边界、梯度、检查点恢复和完整v3 CPU重放。"""
import re
import subprocess
import sys
import pytest
import torch
from transformers import T5Config
from gridpath.types import Grid
from gridpath.verify_set import config, runtime, study
from gridpath.verify_set.model import feature, collate, OffsetSetHead, SetStepVerifier
from gridpath.verify_levels.representation import render
from gridpath.planning import protocol
from gridpath.planning.model import path_loss


class Tokenizer:
    pad_token_id = 0
    def __call__(self, text, **kwargs):
        self.text = text
        return {'input_ids':[self.convert_tokens_to_ids(x) for x in re.findall(r'<extra_id_\d+>|\S+', text)]}
    def convert_tokens_to_ids(self, token):
        return {'<extra_id_0>':2, '<extra_id_1>':3}.get(token, 4)


GRID = Grid(6,6,frozenset({(1,2),(3,3)}),(2,2),(0,3))


def test_relation_text_exact_offsets_continue_after_collision_and_unknown():
    tok = Tokenizer()
    f = feature(tok,GRID,'up jump up',2048)
    assert tok.text == render(GRID,'up jump up','relation')
    assert f['obstacle_offsets'] == [[[0,0],[2,1]],[[0,0],[2,1]],[[1,0],[3,1]],[]]
    assert f['kinds'] == [0,0,0,1]
    assert 'CENTER' not in tok.text and 'reason=' not in tok.text
    # 预测特征没有标签，既不检查碰撞也不按真首错终止。
    assert 'labels' not in f


def test_no_rule_checks_or_executor_in_features(monkeypatch):
    def forbidden(*args):raise AssertionError('不允许调用执行器或占据查询')
    from gridpath import executor
    monkeypatch.setattr(executor,'execute',forbidden)
    class Obstacles:
        def __iter__(self):return iter(GRID.obstacles)
        def __contains__(self,value):return forbidden()
    class Input:
        rows=cols=6
        start,goal,obstacles=GRID.start,GRID.goal,Obstacles()
        in_bounds=forbidden
    assert feature(Tokenizer(),Input(),'up up up',2048)['obstacle_offsets']


def test_empty_and_padded_sets_and_batches():
    empty = Grid(6,6,frozenset(),(2,2),(0,3))
    rows = [feature(Tokenizer(),empty,'',2048,[4]),feature(Tokenizer(),GRID,'up right',2048,[1,-100,-100])]
    inputs, labels = collate(rows,0,'cpu')
    assert inputs['obstacle_offsets'].shape==(2,3,2,2)
    assert not inputs['obstacle_mask'][0].any()
    assert not inputs['obstacle_mask'][1,-1].any()
    assert labels.tolist()==[[4,-100,-100],[1,-100,-100]]
    head = OffsetSetHead(16,0.).eval()
    out = head(torch.randn(2,3,16),inputs['obstacle_offsets'],inputs['obstacle_mask'])
    assert torch.isfinite(out).all()


def test_attention_set_permutation_padding_invariance_and_gradients():
    torch.manual_seed(42)
    head = OffsetSetHead(16,0.).eval()
    hidden = torch.randn(2,3,16,requires_grad=True)
    offsets = torch.randn(2,3,4,2)
    mask = torch.ones(2,3,4,dtype=torch.bool)
    a = head(hidden,offsets,mask)
    order = [2,0,3,1]
    b = head(hidden,offsets[:,:,order],mask[:,:,order])
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
    padded = torch.cat([offsets,torch.full((2,3,2,2),9999.)],dim=2)
    masks = torch.cat([mask,torch.zeros(2,3,2,dtype=torch.bool)],dim=2)
    torch.testing.assert_close(a,head(hidden,padded,masks))
    a.square().sum().backward()
    for module in (head.pair[0],head.query,head.project,head.output):
        assert module.weight.grad is not None and module.weight.grad.abs().sum()>0


def test_small_cpu_network_mask_loss_and_checkpoint_roundtrip(tmp_path):
    cfg = T5Config(vocab_size=32,d_model=16,d_ff=32,num_layers=1,num_heads=2,d_kv=8,dropout_rate=0.)
    network = SetStepVerifier(cfg).eval()
    inputs, labels = collate([feature(Tokenizer(),GRID,'up right',2048,[1,-100,-100])],0,'cpu')
    logits = network(**inputs)
    assert logits.shape==(1,3,6) and torch.isfinite(logits).all()
    assert (logits[:,:2,4:]==-1e4).all() and (logits[:,2,:4]==-1e4).all()
    loss = path_loss(logits,labels)
    assert torch.isfinite(loss)
    loss.backward()
    assert network.classifier.query.weight.grad is not None
    network.save_pretrained(tmp_path)
    restored = SetStepVerifier.from_pretrained(tmp_path,local_files_only=True).eval()
    torch.testing.assert_close(logits,restored(**inputs),rtol=0,atol=0)


def test_scope_restores_on_exception():
    from gridpath.planning import model, verification
    before = model.StepVerifier, model.collate, protocol.feature, verification.feature, verification.collate
    with pytest.raises(RuntimeError):
        with runtime.network_scope():
            assert model.StepVerifier is SetStepVerifier and protocol.feature is feature
            raise RuntimeError('测试恢复')
    assert before==(model.StepVerifier,model.collate,protocol.feature,verification.feature,verification.collate)


@pytest.mark.parametrize('model',('t5_base','t5_small','flan_t5_base','flan_t5_small'))
def test_config_budgets_and_independent_identity(model):
    cfg = config.config_for(config.METHOD,model)
    assert cfg['max_updates']==750 and cfg['max_total_epochs']==3 and cfg['train_verify']==1000
    assert cfg['train_generate']+cfg['train_verify']==4000
    assert cfg['generation_tokens']==64 and cfg['verify_source_tokens']==2048
    assert cfg['calibration']=='none' and cfg['training_overlay']=='none'
    assert cfg['run_directory']==f'checkpoints/{config.METHOD}/{model}/verify'
    assert study.name('relation')=='improvement_verify_relation_v3'


def test_completed_training_is_never_appended(tmp_path,monkeypatch):
    from gridpath.experiments import training
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    monkeypatch.setattr(config,'config_for',lambda *args:{'run_directory':'source'})
    (tmp_path/'source').mkdir()
    (tmp_path/'source/completed.json').write_text('{"status":"complete"}')
    monkeypatch.setattr(config,'completed_model',lambda *args:None)
    monkeypatch.setattr(training,'run',lambda *args,**kwargs:pytest.fail('不能追加轮数'))
    assert runtime.train('t5_base')['new_training_updates']==0


def test_existing_test_model_set_cannot_be_overwritten(tmp_path,monkeypatch):
    from gridpath.training_config import write_json
    monkeypatch.setattr(study,'ROOT',tmp_path)
    method = study.name('relation')
    write_json(tmp_path/f'manifests/test_usage_{method}.json',{})
    write_json(tmp_path/f'configs/{method}/primary_model.json',{'candidates':[{'model':'t5_base'}]})
    monkeypatch.setattr(sys,'argv',['verify_5level_v3.py','evaluate','--models','flan_t5_base','--levels','relation'])
    monkeypatch.setattr(study.inherited_runtime,'run',lambda *args:pytest.fail('必须先检查集合，不能启动推理'))
    with pytest.raises(ValueError,match='开发模型集合'):
        study.main()


def test_actual_structured_update_uses_set_collator_and_restores():
    from gridpath.experiments.training import structured_update
    cfg = T5Config(vocab_size=32,d_model=16,d_ff=32,num_layers=1,num_heads=2,d_kv=8,dropout_rate=0.)
    network = SetStepVerifier(cfg)
    optimizer = torch.optim.AdamW(network.parameters(),lr=.001)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1.)
    rows = [feature(Tokenizer(),GRID,'up right',2048,[1,-100,-100])]
    with runtime.network_scope():
        report = structured_update(network,optimizer,scheduler,rows,Tokenizer(),{'precision':'fp32','max_grad_norm':1.})
    assert report['loss']>0 and torch.isfinite(torch.tensor(report['grad_norm']))


@pytest.mark.parametrize('split',('dev','test_id','test_ood'))
def test_full_v3_protocol_replay_and_comparison(tmp_path,monkeypatch,split):
    from gridpath.baseline_v3 import evaluation
    from gridpath.baseline_v3.data import load
    from gridpath.baseline_v3.config import config_for
    from gridpath.inference import Prediction
    data = load([split+'_'+k for k in ('generate','verify','repair_seeds','records','samples')])
    cfg = config_for('v3','t5_base','generate')
    def g(text):return Prediction('jump',2)
    def plain(grid,candidate):return Prediction('valid',0),dict(executor_used=False,verifier_kind='plain_seq2seq',raw_output='valid')
    baseline = tmp_path/f'results/v3/t5_base/{split}'
    evaluation.evaluate_with_predictors('t5_base',cfg,data,split,g,plain,baseline,{'fingerprint':'fake'})
    method = config.METHOD
    args = {**cfg,'method':method}
    def v(grid,candidate):
        n = len(protocol.actions_of(candidate))
        return Prediction('valid',0),dict(executor_used=False,tags=[0]*n+[4],input_tokens=50)
    directory = tmp_path/f'results/{method}/t5_base/{split}'
    with runtime.active():
        report = evaluation.evaluate_with_predictors('t5_base',args,data,split,g,v,directory,{'fingerprint':'fake','V':'fake'})
        assert report['panel_sizes']['fixed_verification']==140
        assert report['panel_sizes']['controlled_repair_candidates']==80
        assert report['record_budget']['planned_records']==820
        assert report['state_tracking']['design']=='relation_branch_architecture_extension'
        # 使用保存任务记录重放，任何新模型调用都应失败。
        def forbidden(*args):pytest.fail('CPU重放不得重新推理')
        again = evaluation.evaluate_with_predictors('t5_base',args,data,split,forbidden,forbidden,directory,{'fingerprint':'fake','V':'fake'},False)
        assert again==report
    monkeypatch.setattr(study,'ROOT',tmp_path)
    assert study.compare(['relation_set'],['t5_base'],split)['same_G_and_executor_outputs']


@pytest.mark.parametrize('args',[
    ['train','--split','test_id'],['test','--split','dev'],
    ['prepare','--levels','all','relation_set'],['prepare','--models','t5_base','t5_base']])
def test_invalid_cli_options_reject_before_model(args):
    result = subprocess.run([sys.executable,str(config.ROOT/'scripts/internal/verify_5level_v3.py'),*args],capture_output=True,text=True)
    assert result.returncode==2
