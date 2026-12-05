from baseline.common.provenance import dataset_identity
"""新实验的独立身份、目录和只读数据入口。"""
import importlib.metadata
from pathlib import Path
import yaml

from baseline.common.training_config import read_json, read_rows, write_json, sha256, digest, model_keys
from baseline import config as baseline
from baseline.data import ROOT, MANIFEST
from improve_verify.tracker_components import METHOD as ORIGINAL
from improve_verify.tracker_components import config as original

from baseline.common.training_helpers import validate_checkpoint
from improve_verify.pathwise_tracker import METHOD, TRAINING, VARIANTS, SPLITS

RECIPE = ROOT / f'configs/{METHOD}.yaml'
RESULTS = ROOT / 'results' / METHOD


def recipe():
    value = yaml.safe_load(RECIPE.read_text())
    expected = dict(version='gridpath.verify_multitask_pathwise.v3.2', method=METHOD,
        baseline='v3', primary_model='t5_base', training_records={'generate': 3000, 'verify': 1000, 'repair': 0},
        max_epochs=3, seed=42, variants=list(VARIANTS),
        architecture='unchanged_learned_tracker_and_T5_residual',
        prompt='unchanged_format_only_and_static_input_copies', decision_weight=1.0,
        hard_clean_weight=.25, auxiliary_coordinate_weight=.5, auxiliary_spatial_weight=.5,
        calibration_records=200, local_calibration='original_four_independent_balanced_biases',
        development_diagnostic_folds=5, evaluation_panels=['C140', 'G60'], repair_evaluation=False)
    if value != expected:
        raise ValueError('实验配方固定，不得按测试调参或接入修复候选')
    from baseline.common.provenance import artifact
    return artifact('policy:tracker',value)


def config_for(model):
    if model not in model_keys():
        raise ValueError('未知模型')
    r = recipe()
    return {**original.config_for(ORIGINAL, model), 'method': TRAINING,
            'run_directory': f'checkpoints/{METHOD}/{model}/verify',
            'hard_clean_weight': r['hard_clean_weight'], 'diagnostic_decision_weight': 1.0}


def source_files():
    from baseline.common.provenance import source_files as current_sources
    return current_sources()

def sources():
    from baseline.common.provenance import sources as compatible_sources
    return compatible_sources('tracker',{str(p.relative_to(ROOT)):sha256(p) for p in source_files()})


def frozen_rows(name):
    """只读冻结文件；不调用build/audit，也不写既有manifest。"""
    manifest = read_json(MANIFEST)
    for path, expected in manifest['sources'].items():
        if sha256(ROOT/path) != expected:
            raise ValueError('冻结数据源码发生变化：' + path)
    item = manifest['files'][name]
    if sha256(ROOT/item['path']) != item['sha256']:
        raise ValueError('冻结数据被修改：' + name)
    rows = read_rows(ROOT/item['path'])
    if len(rows) != item['count']:
        raise ValueError('冻结记录数不符')
    return rows


def verification_rows(model, split):
    """只读原C140和baseline v3最初G60；标签仅供训练开发诊断/离线评价。"""
    if split not in SPLITS:
        raise ValueError('未知分区')
    from baseline.records.data import canonical_row
    from baseline.planning.protocol import actions_of
    rows = []
    hashes = {}
    base = ROOT/f'results/v3/{model}/{split}'
    for panel, key in [('C140', 'verify'), ('G60', 'generate')]:
        for row in frozen_rows(split + '_' + key):
            if key == 'generate':
                path = base/'cases'/f'{row["sample_id"]}.json'
                case = read_json(path)
                if case['row_digest'] != digest(row):
                    raise ValueError('baseline G记录来源不符')
                hashes[str(path.relative_to(ROOT))] = sha256(path)
                row = canonical_row({**row, 'task': 'VERIFY',
                                     'candidate_plan': actions_of(case['initial']['text'])})
            rows.append({'panel': panel, 'row': row})
    if len(rows) != 200 or len({x['row']['sample_id'] for x in rows}) != 200:
        raise ValueError('必须为C140+G60共200独立实例')
    return rows, hashes


def training_binding(model, verify_weights=False):
    cfg = config_for(model)
    train = frozen_rows('train_verify')
    if len(train) != 1000 or sum(r['is_valid'] for r in train) != 500:
        raise ValueError('只允许固定V1000、有效无效各500')
    from collections import Counter
    counts = Counter(r['error_reason'] for r in train if not r['is_valid'])
    if sorted(counts.values()) != [125]*4:
        raise ValueError('四错误类型必须各125')
    dev, gh = verification_rows(model, 'dev')
    payload = {'experiment': METHOD, 'config': cfg, 'dataset': dataset_identity(MANIFEST),
        'model': baseline.pretrained_card(model, cfg, verify_weights), 'sources': sources(),
        'train_ids': digest([r['sample_id'] for r in train]), 'dev_G_sources': gh,
        'packages': {p: importlib.metadata.version(p) for p in ('torch', 'transformers', 'numpy')},
        'initialization': 'original_pretrained_encoder_zero_displacements_seed42',
        'training_records': 1000, 'max_exposures': 3000, 'max_updates': 750,
        'repair_records': 0, 'new_prompt_facts': False}
    identity={'fingerprint':digest(payload),**payload}
    from baseline.common.provenance import artifact
    accepted=artifact('train:tracker:'+model,identity)
    return accepted['config'] if accepted is not identity else cfg,train,[x['row'] for x in dev],accepted


def completed_model(model):
    cfg, _, _, identity = training_binding(model)
    directory = ROOT/cfg['run_directory']
    done = read_json(directory/'completed.json')
    trained = read_json(directory/'run.json')
    meta = validate_checkpoint(directory/'latest', trained['fingerprint'])
    if trained != identity:raise ValueError('训练身份不符合当前实现或显式迁移记录')
    if (done['fingerprint'] != trained['fingerprint'] or meta['binding'] != trained
            or done['state'] != meta['state'] or done['state']['global_step'] != 750
            or done['state']['consumed_examples'] != 3000):
        raise ValueError('只允许独立训练750步、三遍末权重，禁止续训旧模型')
    # 如实返回实际训练身份，不把旧checkpoint伪装成重构后重新训练的模型。
    return cfg, directory/'latest', trained




def source_model(model,network):
    if network!='balanced':raise ValueError('只读取本方法递推分支')
    cfg,path,binding=completed_model(model)
    files={k:v for k,v in read_json(path/'checkpoint.json')['files'].items() if k!='training_state.pt'}
    return cfg,path,{'network':network,'model':model,'V':binding['fingerprint'],'V_files':files}


def write_frozen(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError('已有不同身份的产物，拒绝覆盖：' + str(path))
    else:
        write_json(path, value)


def budget(model, stage):
    from baseline.common.resources import GPUBudget
    cfg = config_for(model)
    return GPUBudget(baseline.LEDGER, cfg['gpu_hours_cap'], cfg['session_wall_seconds'], f'{METHOD}:{model}:{stage}')


def require_device(device='cuda:0', min_free_gib=4.):
    import torch
    if not torch.isfinite(torch.tensor(min_free_gib)) or min_free_gib < 0:
        raise ValueError('最小空闲显存必须非负且有限')
    target = torch.device(device)
    if target.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('正式网络训练/推理只允许CUDA；CPU检查用prepare/review/pytest')
    torch.cuda.set_device(target)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('需要BF16')
    free, _ = torch.cuda.mem_get_info(target)
    if free < min_free_gib * 1024**3:
        raise RuntimeError(f'空闲显存{free/1024**3:.2f}GiB，低于要求{min_free_gib}GiB')
    return target

