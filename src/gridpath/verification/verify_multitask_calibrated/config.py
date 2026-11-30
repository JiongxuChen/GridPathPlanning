"""独立校准身份；源网络、数据、已发表结果均保持只读。"""
from pathlib import Path
import yaml
from ..verify_multitask_tracker import config as source
from ..baseline_v3.data import ROOT,MANIFEST,load
from ..training_config import read_json,write_json,digest,sha256
from ..experiments.data import canonical_row
from ..planning.protocol import actions_of,aggregate
from . import METHOD,ABLATION,SOURCE,method_for

RECIPE=ROOT/'configs/verify_multitask_calibrated_v3.yaml'
LEDGER=source.LEDGER


def recipe():
    r=yaml.safe_load(RECIPE.read_text())
    expected={'version':'gridpath.verify_multitask_calibrated.v3.1','primary_model':'t5_base','baseline':'v3',
        'source_verifier':SOURCE,'calibration_split':'dev','calibration_records':200,
        'parameters':['obstacle_collision','out_of_bounds','invalid_action_token','goal_not_reached'],
        'objective':'per_record_then_global_class_balanced_error','tie_break':'closest_to_zero_then_smaller_bias',
        'fusion':'retain_full_T5_and_spatial_logits','prompt_information':'unchanged_raw_grid_numbered_actions',
        'new_backbone_updates':0,'new_training_records':0}
    if r!=expected:raise ValueError('固定四维开发校准，不根据测试改配置')
    return r


def config_for(method,model):
    name=method_for(method)
    return {**source.config_for(SOURCE,model),**recipe(),'method':name,'source_training_method':SOURCE,
            'calibration_directory':f'configs/{name}/{model}'}


def source_files():
    return sorted(set(source.source_files()+list(Path(__file__).parent.glob('*.py'))+[
        RECIPE,ROOT/'scripts/internal/verify_multitask_calibrated_v3.py',ROOT/'scripts/internal/run_verify_multitask_calibrated_v3.sh',
        ROOT/'src/gridpath/verify_multitask_tracker/runtime.py',ROOT/'src/gridpath/verify_multitask_tracker/reporting.py']))


def development_source(model):
    _,vpath,vb=source.completed_model(SOURCE,model)
    root=ROOT/f'results/{SOURCE}/{model}/dev'
    b=read_json(root/'binding.json');summary=read_json(root/'summary.json')
    files={k:v for k,v in read_json(vpath/'checkpoint.json')['files'].items() if k!='training_state.pt'}
    if (b['V']!=vb['fingerprint'] or b['V_files']!=files or summary['fingerprint']!=b['fingerprint'] or
        (summary['method'],summary['model'],summary['split'])!=(SOURCE,model,'dev') or b['dataset']!=sha256(MANIFEST)):
        raise ValueError('需要同一冻结网络的完整dev预测')
    if read_json(ROOT/f'results/{SOURCE}/review_dev.json')['status']!='passed':raise ValueError('先完成源开发CPU复核')
    data=load(['dev_verify','dev_generate']);records=[];hashes={}
    for key in ('verify','generate'):
        for row in data['dev_'+key]:
            path=root/('verification_cases' if key=='verify' else 'cases')/f'{row["sample_id"]}.json'
            c=read_json(path)
            if c['row_digest']!=digest(row):raise ValueError('源开发候选变更')
            r=row if key=='verify' else canonical_row({**row,'task':'VERIFY','candidate_plan':actions_of(c['initial']['text'])})
            detail=c['self_verification']['detail']
            if c['self_verification']['prediction']['failure'] is not None:raise ValueError('校准源需完整逐步概率，不得忽略接口失败')
            if aggregate(detail['tags'],len(r['candidate_plan']))!=c['self_verification']['effective_label']:raise ValueError('源标签与逐步分数不一致')
            records.append({'sample_id':row['sample_id'],'split':'dev','panel':'C140' if key=='verify' else 'G60',
                            'labels':r['trace_labels'],'probabilities':detail['probabilities']})
            hashes[str(path.relative_to(ROOT))]=sha256(path)
    if len(records)!=200 or len({r['sample_id'] for r in records})!=200:raise ValueError('严格复用开发G60+C140共200记录')
    identity={'source_method':SOURCE,'model':model,'V':vb['fingerprint'],'V_files':files,
              'dataset':sha256(MANIFEST),'source_dev_fingerprint':b['fingerprint'],'dev_files':hashes}
    return records,identity


def calibration_path(method,model):return ROOT/config_for(method,model)['calibration_directory']/'calibration.json'


def fit_calibration(method,model):
    from .calibration import fit
    name=method_for(method);records,identity=development_source(model)
    result=fit(records) if name==METHOD else {'biases':[0.,0.,0.,0.],'fit_split':None,'records':0,'heads':{}}
    value={'method':name,'model':model,'policy':recipe(),'source':identity,'calibration':result,
           'development_records_digest':digest(records),
           'sources':{str(p.relative_to(ROOT)):sha256(p) for p in source_files()}}
    value={'fingerprint':digest(value),**value};path=calibration_path(name,model)
    # 已写入则必须逐字身份相同，不允许悄悄重新拟合或在测试后替换。
    if path.exists() and read_json(path)!=value:raise ValueError('校准身份已冻结，拒绝覆盖；请保留现有实验')
    write_json(path,value)
    return {'method':name,'model':model,'fingerprint':value['fingerprint'],'biases':result['biases'],
            'new_training_updates':0,'dev_only':True,'path':str(path.relative_to(ROOT))}


def completed_model(method,model):
    cfg=config_for(method,model);value=read_json(calibration_path(method,model));_,vpath,vb=source.completed_model(SOURCE,model)
    body={k:v for k,v in value.items() if k!='fingerprint'}
    if value['fingerprint']!=digest(body) or value['method']!=cfg['method'] or value['model']!=model or value['policy']!=recipe():raise ValueError('校准身份不符')
    current={str(p.relative_to(ROOT)):sha256(p) for p in source_files()}
    if value['sources']!=current or value['source']['V']!=vb['fingerprint'] or value['source']['dataset']!=sha256(MANIFEST):raise ValueError('源权重/数据/代码变更，拒绝复用偏置')
    actual_files={k:v for k,v in read_json(vpath/'checkpoint.json')['files'].items() if k!='training_state.pt'}
    if value['source']['V_files']!=actual_files:raise ValueError('校准绑定的V实际权重文件已改变')
    fitted=value['calibration']
    if cfg['method']==ABLATION:
        if fitted['biases']!=[0.,0.,0.,0.] or fitted['fit_split'] is not None:raise ValueError('零偏置消融不得使用拟合参数')
    elif fitted['fit_split']!='dev' or fitted['records']!=200:
        raise ValueError('仅允许200条开发记录的四偏置校准')
    for key,expected in value['source']['dev_files'].items():
        if sha256(ROOT/key)!=expected:raise ValueError('校准开发来源被改变')
    return {**cfg,'calibration_biases':value['calibration']['biases']},vpath,value


def evaluation_binding(method,model,split):
    basecfg,_,base,gpath,_=source.evaluation_binding(SOURCE,model,split)
    vcfg,vpath,vb=completed_model(method,model)
    cfg={**basecfg,'method':vcfg['method'],'calibration_biases':vcfg['calibration_biases']}
    payload={**base,'method':vcfg['method'],'V':vb['fingerprint'],'source_V':vb['source']['V'],
        'calibration_fingerprint':vb['fingerprint'],'calibration_biases':vcfg['calibration_biases'],
        'sources':{str(p.relative_to(ROOT)):sha256(p) for p in source_files()},
        'protocol':'G60_C140_shared_invalid80_four_routes_one_attempt_fixed_calibration'}
    payload.pop('fingerprint',None)
    return cfg,vcfg,{'fingerprint':digest(payload),**payload},gpath,vpath


def budget(method,model,stage):
    from ..resources import GPUBudget
    cfg=config_for(method,model)
    return GPUBudget(LEDGER,cfg['gpu_hours_cap'],cfg['session_wall_seconds'],f'{cfg["method"]}:{model}:{stage}')
