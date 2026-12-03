"""独立原始初始化、固定三遍末权重；不修改既有训练身份。"""
import importlib.metadata
from pathlib import Path
import yaml
from ..baseline_v3 import config as baseline
from ..baseline_v3.data import ROOT,MANIFEST,load
from ..experiments.data import canonical_row
from ..training_config import digest,read_json,write_json,sha256,model_keys
from ..training_helpers import validate_checkpoint
from ..planning.protocol import actions_of
from . import METHOD,ABLATION,method_for

RECIPE=ROOT/'configs/verify_multitask_tracker_v3.yaml'
LEDGER=baseline.LEDGER


def config_for(method,model,role='verify'):
    method=method_for(method)
    if role!='verify':raise ValueError('本方法只训练验证器，G/修复只读复用baseline v3')
    recipe=yaml.safe_load(RECIPE.read_text())
    expected={'version':'gridpath.verify_multitask_tracker.v3.1','primary_model':'t5_base','stage':'Part 2','baseline':'v3',
        'verifier':'learned_displacement_and_neural_spatial_heads','representation':'raw_grid_numbered_actions_and_typed_input_copies',
        'auxiliary_weight':.5,'spatial_auxiliary_weight':.5,'transition_learning_rate':.01,'coordinate_classes':8,
        'grid_side':6,'spatial_width':32,'context_residual_bound':.5,'decoder':'local_greedy',
        'checkpoint_policy':'fixed_final_epoch_latest'}
    if recipe!=expected:raise ValueError('方法预先固定，禁止按测试结果修改超参')
    return {**baseline.config_for('v3',model,role),**recipe,'method':method,'structured':True,
            'auxiliary_weight':0. if method==ABLATION else .5,
            'run_directory':f'checkpoints/{method}/{model}/verify'}


def source_files():
    from ..experiments.config import source_files as training_sources
    files=baseline.source_files('v3')+training_sources('v3')+list(Path(__file__).parent.glob('*.py'))
    files += [RECIPE,ROOT/'scripts/internal/verify_multitask_tracker_v3.py',ROOT/'scripts/internal/run_verify_multitask_tracker_v3.sh']
    files += [ROOT/f'src/gridpath/{name}.py' for name in (
        'planning/model','planning/verification','coordinate_verifier/targets','coordinate_verifier/objective',
        'verify_levels/representation','verify_levels/__init__','verify_v3/reporting')]
    return sorted(set(files))


def dev_rows(model):
    rows=load(['dev_verify','dev_generate']);generated=[];source={}
    root=ROOT/f'results/v3/{model}/dev'
    for r in rows['dev_generate']:
        p=root/'cases'/f'{r["sample_id"]}.json'
        case=read_json(p)
        generated.append(canonical_row({**r,'task':'VERIFY','candidate_plan':actions_of(case['initial']['text'])}))
        source[str(p.relative_to(ROOT))]=sha256(p)
    return rows['dev_verify']+generated,source


def binding_for(method,model,role='verify',verify_weights=False):
    cfg=config_for(method,model,role);train=load(['train_verify'])['train_verify'];dev,dev_sources=dev_rows(model)
    _,gpath,gb=baseline.completed_model('v3',model,'generate')
    payload={'experiment':METHOD,'config':cfg,'dataset':sha256(MANIFEST),
             'model':baseline.pretrained_card(model,cfg,verify_weights),
             'train_ids':digest([r['sample_id'] for r in train]),
             'sources':{str(p.relative_to(ROOT)):sha256(p) for p in source_files()},
             'packages':{p:importlib.metadata.version(p) for p in ('torch','transformers','numpy')},
             'dev_G_sources':dev_sources,'initialization':'original_pretrained_encoder_and_zero_displacements_seed42',
             'baseline_G':{'fingerprint':gb['fingerprint'],'files':read_json(gpath/'checkpoint.json')['files']}}
    return cfg,train,dev,{'fingerprint':digest(payload),**payload}


def completed_model(method,model,role='verify'):
    cfg,_,_,identity=binding_for(method,model,role);run=ROOT/cfg['run_directory']
    done=read_json(run/'completed.json');meta=validate_checkpoint(run/'latest',identity['fingerprint'])
    if (done['fingerprint']!=identity['fingerprint'] or meta['binding']!=identity or done['state']!=meta['state'] or
        done['state']['global_step']!=750 or done['state']['consumed_examples']!=3000):
        raise ValueError('必须使用本方法750步/三遍末权重，不得续训旧方法')
    return cfg,run/'latest',identity


def budget(method,model,stage):
    from ..resources import GPUBudget
    cfg=config_for(method,model)
    return GPUBudget(LEDGER,cfg['gpu_hours_cap'],cfg['session_wall_seconds'],f'{cfg["method"]}:{model}:{stage}')


def evaluation_binding(method,model,split):
    method=method_for(method);gcfg,gpath,gb=baseline.completed_model('v3',model,'generate')
    vcfg,vpath,vb=completed_model(method,model)
    base=read_json(ROOT/f'results/v3/{model}/{split}/summary.json')
    bb=read_json(ROOT/f'results/v3/{model}/{split}/binding.json')
    def files(path):return {k:v for k,v in read_json(path/'checkpoint.json')['files'].items() if k!='training_state.pt'}
    if (base['method'],base['model'],base['split'])!=('v3',model,split) or bb['G']!=gb['fingerprint'] or bb['G_files']!=files(gpath) or base['fingerprint']!=bb['fingerprint']:
        raise ValueError('需要同一baseline v3 G及同分区结果')
    payload={'method':method,'model':model,'split':split,'G':gb['fingerprint'],'V':vb['fingerprint'],
             'G_files':files(gpath),'V_files':files(vpath),'dataset':sha256(MANIFEST),
             'baseline_evaluation':base['fingerprint'],'sources':{str(p.relative_to(ROOT)):sha256(p) for p in source_files()},
             'protocol':'G60_C140_shared_invalid80_four_routes_one_attempt'}
    cfg={**gcfg,'method':method,**{k:vcfg[k] for k in ('auxiliary_weight','spatial_auxiliary_weight')}}
    return cfg,vcfg,{'fingerprint':digest(payload),**payload},gpath,vpath
