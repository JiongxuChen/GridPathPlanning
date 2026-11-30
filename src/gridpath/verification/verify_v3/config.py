"""v3只改变评价协议；训练来源保留v2的身份与三遍上限。"""
from pathlib import Path
import yaml
from ..baseline_v3 import config as baseline
from ..baseline_v3.data import ROOT,MANIFEST,load
from ..training_config import read_json,write_json,digest,sha256,model_keys
from . import method_for,family_methods

LEDGER=baseline.LEDGER


def source_module(method):
    item=method_for(method)
    if item.family=='4level':
        from ..verify_levels import config
    else:
        from ..verify_multitask import config
    return config


def recipe_for(family):
    path=ROOT/f'configs/verify_{"4level" if family=="4level" else "multitask"}_v3.yaml'
    recipe=yaml.safe_load(path.read_text())
    expected={'version':f'gridpath.verify_{"4level" if family=="4level" else "multitask"}.v3',
              'baseline':'v3','primary_model':'t5_base','methods':[m.key for m in family_methods(family)],
              'training_policy':'inherit_v2_fixed_final','generator_source':'baseline_v3',
              'evaluation_protocol':'G60_C140_shared_invalid80','new_training_records':0,'new_epochs_on_completed_weights':0}
    if recipe!=expected:raise ValueError('v3继承方法/训练方案，仅切换评价协议，不按测试调配置')
    return path,recipe


def config_for(method,model):
    item=method_for(method)
    if model not in model_keys():raise ValueError('未知模型')
    _,recipe=recipe_for(item.family)
    original=source_module(item.name).config_for(item.source,model)
    return {**original,'method':item.name,'baseline':'v3','source_training_method':item.source,
            'evaluation_protocol':recipe['evaluation_protocol'],'training_policy':recipe['training_policy']}


def completed_model(method,model):
    item=method_for(method)
    _,path,binding=source_module(item.name).completed_model(item.source,model)
    return config_for(item.name,model),path,binding


def source_files(method):
    item=method_for(method)
    files=baseline.source_files('v3')+source_module(item.name).source_files()
    files+=list(Path(__file__).parent.glob('*.py'))+[recipe_for(item.family)[0]]
    entry='verify_4level_v3' if item.family=='4level' else 'verify_multitask_v3'
    files += [ROOT/f'scripts/{entry}.py',ROOT/f'scripts/run_{entry}.sh']
    return sorted(set(files))


def evaluation_binding(method,model,split):
    item=method_for(method)
    gcfg,gpath,gb=baseline.completed_model('v3',model,'generate')
    vcfg,vpath,vb=completed_model(item.name,model)
    base=read_json(ROOT/f'results/v3/{model}/{split}/summary.json')
    base_binding=read_json(ROOT/f'results/v3/{model}/{split}/binding.json')
    if (base['method'],base['model'],base['split'])!=('v3',model,split):raise ValueError('需要相同模型/分区的baseline v3结果')
    if base_binding['G']!=gb['fingerprint'] or base['fingerprint']!=base_binding['fingerprint']:
        raise ValueError('baseline v3结果的G训练来源发生变化')
    def files(path):return {k:v for k,v in read_json(path/'checkpoint.json')['files'].items() if k!='training_state.pt'}
    if base_binding['G_files']!=files(gpath):raise ValueError('baseline v3生成权重不一致')
    cfg={**gcfg,'method':item.name,'baseline':'v3','source_training_method':item.source}
    if item.family=='4level':
        cfg.update(representation_level=item.key,level_number=item.level,level_title=item.title)
    else:cfg['auxiliary_weight']=vcfg['auxiliary_weight']
    payload={'method':item.name,'model':model,'split':split,'G':gb['fingerprint'],'V':vb['fingerprint'],
             'G_files':files(gpath),'V_files':files(vpath),'dataset':sha256(MANIFEST),
             'baseline_evaluation':base['fingerprint'],'baseline_G_source':baseline.weight_source(),
             'source_training_method':item.source,'training_policy':'inherit_v2_fixed_final',
             'sources':{str(p.relative_to(ROOT)):sha256(p) for p in source_files(item.name)},
             'protocol':'G60_C140_shared_invalid80_four_routes_one_attempt'}
    return cfg,vcfg,{'fingerprint':digest(payload),**payload},gpath,vpath


def budget(method,model,stage):
    from ..resources import GPUBudget
    cfg=config_for(method,model)
    return GPUBudget(LEDGER,cfg['gpu_hours_cap'],cfg['session_wall_seconds'],f'{cfg["method"]}:{model}:{stage}')


def train(method,model,pilot=False):
    """需要新模型时执行继承的v2训练；已完成权重只读复用，绝不追加三遍。"""
    item=method_for(method);module=source_module(item.name);cfg=module.config_for(item.source,model)
    directory=ROOT/cfg['run_directory']
    if (directory/'completed.json').exists():
        _,path,binding=completed_model(item.name,model)
        return {'status':'reused_complete','method':item.name,'source_training_method':item.source,
                'checkpoint':str(path.relative_to(ROOT)),'training_fingerprint':binding['fingerprint'],'new_training_updates':0}
    # 只允许继承的原始750步训练，支持pilot续训；不从已完成检查点继续更新。
    if item.family=='4level':
        from ..verify_levels.runtime import train as inherited_train
    else:
        from ..verify_multitask.runtime import train as inherited_train
    result=inherited_train(item.source,model,pilot=pilot)
    return {**result,'evaluation_method':item.name,'source_training_method':item.source}
