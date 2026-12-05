"""额外迁移评价的固定来源、独立目录与累计资源预算。"""
from pathlib import Path
from baseline.common.training_config import ROOT,read_json,write_json,sha256,digest
from baseline import config as baseline
from test_7x7.data import recipe,MANIFEST
from improve_verify.pathwise_study import config as pathwise,runtime
from baseline.common.resources import GPUBudget

RESULTS=ROOT/'results/test_7x7'

def sources():
    from baseline.common.provenance import source_files,sources as imported_sources
    current={str(p.relative_to(ROOT)):sha256(p) for p in source_files()}
    return imported_sources('test_7x7',current)

def frozen(path,value):
    if path.exists() and read_json(path)!=value:raise ValueError('7×7来源变化，拒绝覆盖：'+str(path))
    if not path.exists():write_json(path,value)

def model_source(model,role):
    if role in ('generate','verify'):
        cfg,path,identity=baseline.completed_model('v3',model,role)
    else:cfg,path,identity=pathwise.source_model(model,role)
    meta=read_json(path/'checkpoint.json')
    # 检查点保留训练时的原始配置；迁移评价统一使用当前主线协议。
    # 仅复制运行配置，不改写检查点或其来源身份。
    if role in ('generate','verify'):cfg={**cfg,'method':'v3'}
    return cfg,path,{'fingerprint':identity['fingerprint'] if 'fingerprint' in identity else identity['V'],
                     'files':{k:v for k,v in meta['files'].items() if k!='training_state.pt'},'role':role}

def calibration_for(model,network):
    # 6×6开发来源通过既有接口校验；此处没有fit调用。
    _,source=runtime.raw_records(model,network,'dev')
    value=runtime.load_calibration(model,network,source)
    return value['calibration']['local']['biases'],{'fingerprint':value['fingerprint'],'file':str(runtime.calibration_path(model,network).relative_to(ROOT)),
                                                  'sha256':sha256(runtime.calibration_path(model,network)),'fit_grid_size':[6,6]}

def binding(stage,model,split,geometry='size_aware',variant=None,inputs=None):
    payload={'suite':'test_7x7','stage':stage,'model':model,'split':split,'geometry':geometry,'variant':variant,
             'recipe':recipe(),'dataset':sha256(MANIFEST),'sources':sources(),'weights':{},'inputs':inputs or {}}
    roles=('generate','verify') if stage=='baseline' else ('tracker','no_tracker') if stage=='verify' else ('generate','tracker')
    for role in roles:payload['weights'][role]=model_source(model,role)[2]
    if stage!='baseline':
        payload['calibrations']={n:calibration_for(model,n)[1] for n in (('tracker','no_tracker') if stage=='verify' else ('tracker',))}
    return {'fingerprint':digest(payload),**payload}

def budget(label,cfg):
    return GPUBudget(ROOT/'manifests/gpu_budget_total.json',cfg['gpu_hours_cap'],cfg['session_wall_seconds'],'test_7x7:'+label)

def require_device(device,min_free_gib,cfg):
    import torch,gc
    from baseline.common.training_helpers import require_gpu
    if torch.device(device).type!='cuda':raise ValueError('正式迁移推理只接受CUDA设备')
    torch.cuda.set_device(device);require_gpu(cfg)
    gc.collect();torch.cuda.empty_cache();free,total=torch.cuda.mem_get_info()
    if free<min_free_gib*1024**3:raise RuntimeError('当前空闲显存不足，未加载模型；请调整运行时机或--min-free-gib')
    return free,total
