from baseline.common.provenance import dataset_identity
"""独立研究入口；已完成tracker训练身份与所有旧实验均保持只读。"""
from pathlib import Path
import yaml

from baseline.common.training_config import read_json, write_json, sha256, digest, model_keys
from baseline.common.training_helpers import validate_checkpoint
from improve_verify.pathwise_tracker import config as frozen
from improve_verify.pathwise_study import METHOD, VARIANTS

ROOT = frozen.ROOT
RESULTS = ROOT/'results/improvements'/METHOD
RECIPE = ROOT/'configs/pathwise_study_v3.yaml'
MANIFEST = frozen.MANIFEST
verification_rows = frozen.verification_rows
write_frozen = frozen.write_frozen
require_device = frozen.require_device


def recipe():
    value = yaml.safe_load(RECIPE.read_text())
    expected = dict(version='gridpath.pathwise_study.v3.1', method=METHOD, baseline='v3',
        primary_model='t5_base', variants=list(VARIANTS),
        training_records={'generate': 3000, 'verify': 1000, 'repair': 0}, max_epochs=3, seed=42,
        diagnostic_loss='pathwise_equal_decision_and_hard_clean', hard_clean_weight=.25,
        coordinate_auxiliary_weight=.5, tracker_spatial_auxiliary_weight=.5,
        no_tracker_spatial_auxiliary_weight=0., representation='format_only',
        calibration='four_development_biases_or_zero', development_records=200,
        development_diagnostic_folds=5, evaluation_panels=['C140', 'G60'], repair_evaluation=False)
    if value != expected:
        raise ValueError('pathwise四组配方固定，禁止按测试选择超参或引入修复候选')
    return value


def sources():
    from baseline.common.provenance import sources as compatible_sources,source_files
    return compatible_sources('study',{str(p.relative_to(ROOT)):sha256(p) for p in source_files()})


def config_for(model):
    if model not in model_keys():
        raise ValueError('未知模型')
    recipe()
    return {**frozen.config_for(model), 'method': METHOD+'_no_tracker',
        'run_directory': f'checkpoints/{METHOD}/{model}/no_tracker/verify',
        'verifier': 'independent_coordinate_and_status_heads',
        'representation': 'raw_grid_numbered_actions_only', 'tracker': False,
        'spatial_auxiliary_weight': 0., 'auxiliary_weight': .5}


def training_binding(model, verify_weights=False):
    # 复用冻结的数据/预训练资源校验，不读取其他方法的训练权重。
    _, train, dev, base = frozen.training_binding(model, verify_weights)
    cfg = config_for(model)
    payload = {**{k: v for k, v in base.items() if k not in ('fingerprint', 'config', 'sources', 'initialization')},
        'config': cfg, 'sources': sources(), 'recipe': recipe(), 'network': 'no_tracker',
        'initialization': 'original_pretrained_encoder_independent_coordinate_heads_seed42'}
    identity={'fingerprint':digest(payload),**payload}
    from baseline.common.provenance import artifact
    accepted=artifact('train:no_tracker:'+model,identity)
    return accepted['config'] if accepted is not identity else cfg,train,dev,accepted


def completed_no_tracker(model):
    cfg, _, _, identity = training_binding(model)
    directory = ROOT/cfg['run_directory']
    done = read_json(directory/'completed.json')
    meta = validate_checkpoint(directory/'latest', identity['fingerprint'])
    if (read_json(directory/'run.json') != identity or meta['binding'] != identity
            or done['fingerprint'] != identity['fingerprint'] or done['state'] != meta['state']
            or done['state']['global_step'] != 750 or done['state']['consumed_examples'] != 3000
            or sorted(done['state']['evaluated_steps']) != [250, 500, 750]):
        raise ValueError('no_tracker必须独立训练三遍，禁止续用其他损失或未完成的权重')
    from improve_verify.tracker_components.training import state_check
    state_check(done['state'], read_json(directory/'progress.json'), cfg, 1000)
    return cfg, directory/'latest', identity


def source_model(model, network):
    if network == 'tracker':
        cfg, path, identity = frozen.completed_model(model)
    elif network == 'no_tracker':
        cfg, path, identity = completed_no_tracker(model)
    else:
        raise ValueError('未知pathwise网络')
    files = {k: v for k, v in read_json(path/'checkpoint.json')['files'].items() if k != 'training_state.pt'}
    return cfg, path, {'model': model, 'network': network, 'V': identity['fingerprint'], 'V_files': files}


def budget(model, stage):
    from baseline.common.resources import GPUBudget
    cfg = config_for(model)
    return GPUBudget(frozen.baseline.LEDGER, cfg['gpu_hours_cap'], cfg['session_wall_seconds'],
                     f'{METHOD}:{model}:study:{stage}')


def lock_path(models, variants):
    # 允许先跑某个子集、再补全四组；各模型/配置集合各自冻结，不能偷换测试身份。
    key = digest({'models': sorted(models), 'variants': sorted(variants)})[:16]
    return RESULTS/'protocols'/key/'development_lock.json'


def freeze_development(models, variants):
    entries = {}
    for model in models:
        entries[model] = {}
        for variant in variants:
            path = RESULTS/model/'dev'/variant/'summary.json'
            report = read_json(path)
            if report['count'] != 200 or report['sources'] != sources():
                raise ValueError('先完成同一源码下的开发评价；不设性能门槛')
            entries[model][variant] = sha256(path)
    value = {'method': METHOD, 'models': sorted(models), 'variants': sorted(variants),
        'entries': entries, 'sources': sources(), 'dataset': dataset_identity(MANIFEST),
        'selection': 'all_requested_ablations_fixed_third_epoch_no_performance_gate',
        'tests_previously_inspected': True, 'fresh_blind_test': False}
    write_frozen(lock_path(models, variants), value)
    return value


def begin_tests(models, variants):
    path = lock_path(models, variants)
    if not path.exists():
        raise ValueError('请先评价相同模型与消融集合的开发集，再运行test')
    freeze_development(models, variants)
    write_frozen(path.parent/'test_usage.json', {'method': METHOD,
        'development_lock': sha256(path), 'fixed_panel_research': True, 'fresh_blind_test': False})
