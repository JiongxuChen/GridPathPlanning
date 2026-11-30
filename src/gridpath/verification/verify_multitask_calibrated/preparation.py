"""只检查源权重/开发概率，不拟合真实偏置、不运行模型。"""
import time
from ..baseline_v3.data import ROOT,audit
from ..training_config import read_json,write_json
from ..verify_multitask_tracker.preparation import source_integrity
from . import METHOD,method_for
from . import config
from .calibration import observations,TAGS,NAMES


def prepare(methods,models):
    began=time.perf_counter();checked=audit();es=read_json(config.LEDGER)['entries']
    hours=sum(e['wall_seconds'] for e in es)/3600
    if any(e['status']=='running' for e in es) or hours>=20:raise ValueError('先核对会话和累计预算，不清空历史')
    result={'status':'passed','gpu_calls':0,'real_calibration_fit':False,'models':{},
        'methods':[method_for(m) for m in methods],'data':checked,'existing_source_integrity':source_integrity(),
        'gpu_hours_used':hours,'gpu_hours_remaining':20-hours}
    for model in models:
        records,identity=config.development_source(model);counts={}
        for tag,name in zip(TAGS,NAMES,strict=True):
            obs=observations(records,tag)
            if not any(y for _,y,_ in obs) or not any(not y for _,y,_ in obs):raise ValueError('开发概率缺少正负支持')
            counts[name]={'positions':len(obs),'positive_positions':sum(y for _,y,_ in obs)}
        result['models'][model]={'source_V_fingerprint':identity['V'],'dev_records':len(records),
            'calibration_support':counts,'new_backbone_updates':0,'extra_training_records':0,
            'prompt_information_added':False,'source_weights_verified':True,
            'calibration_files_exist':{m:config.calibration_path(m,model).exists() for m in result['methods']}}
    result['cpu_seconds']=time.perf_counter()-began
    write_json(ROOT/f'results/{METHOD}/preparation.json',result)
    return result
