"""独立训练身份；不修改或扩展现有四级来源指纹。"""
import importlib.metadata
from pathlib import Path
import yaml
from ..baseline_v3 import config as baseline
from ..baseline_v3.data import ROOT, MANIFEST, load
from ..experiments import config as original
from ..training_config import digest, sha256, read_json
from ..training_helpers import validate_checkpoint

METHOD = 'improvement_verify_relation_set_v3'
STUDY = 'improvement_verify_5level_v3'
RECIPE = ROOT/'configs/verify_5level_v3.yaml'
LEDGER = baseline.LEDGER


def config_for(method, model, role='verify'):
    if method != METHOD or role != 'verify':
        raise ValueError('第五配置只训练独立验证器')
    recipe = yaml.safe_load(RECIPE.read_text())
    expected = dict(version='gridpath.verify_5level.v3', method=METHOD, primary_model='t5_base',
                    representation_level='relation', attention_width=64, offset_scale=10.,
                    pooling='attention', checkpoint_policy='fixed_final_epoch_latest',
                    training_records=1000, epochs=3, seed=42, calibration='none', training_overlay='none')
    if recipe != expected:
        raise ValueError('固定原始V1000、三遍、关系文本、集合注意力与原始argmax')
    base = original.config_for('v2', model, 'verify')
    return {**base, **recipe, 'method': METHOD, 'structured': True,
            'stage': 'Part 2', 'verifier': 'relation_set_step_tagger', 'generator_source': 'baseline_v3',
            'representation_level': 'relation', 'level_number': 5,
            'level_title': '关系辅助＋可学习集合融合', 'max_updates': 750,
            'evaluate_steps': [250, 500, 750], 'max_target_tokens': 64,
            'generation_tokens': 64, 'run_directory': f'checkpoints/{METHOD}/{model}/verify'}


def source_files():
    return sorted(set(baseline.source_files('v3') + original.source_files('v2') +
                      list(Path(__file__).parent.glob('*.py')) +
                      [ROOT/'src/gridpath/planning/model.py', ROOT/'src/gridpath/planning/verification.py',
                       ROOT/'src/gridpath/verify_levels_v2/representation.py',
                       ROOT/'src/gridpath/verify_levels_v2/__init__.py', RECIPE,
                       ROOT/'scripts/internal/verify_5level_v3.py', ROOT/'scripts/run_verify_5level_v3.sh']))


def binding_for(method, model, role='verify', verify_weights=False):
    cfg = config_for(method, model, role)
    d = load(['train_verify', 'dev_verify'])
    _, gp, gb = baseline.completed_model('v3', model, 'generate')
    payload = dict(config=cfg, dataset=sha256(MANIFEST),
                   model=original.pretrained_card(model, cfg, verify_weights),
                   train_sample_ids=digest([r['sample_id'] for r in d['train_verify']]),
                   sources={str(p.relative_to(ROOT)):sha256(p) for p in source_files()},
                   packages={p:importlib.metadata.version(p) for p in ('torch','transformers','numpy')},
                   baseline_G=dict(training_fingerprint=gb['fingerprint'],
                                   files=read_json(gp/'checkpoint.json')['files']))
    return cfg, d['train_verify'], d['dev_verify'], {'fingerprint':digest(payload), **payload}


def completed_model(method, model):
    cfg, _, _, identity = binding_for(method, model)
    directory = ROOT/cfg['run_directory']
    done = read_json(directory/'completed.json')
    meta = validate_checkpoint(directory/'latest', identity['fingerprint'])
    if (done['fingerprint'] != identity['fingerprint'] or meta['binding'] != identity or
        done['state'] != meta['state'] or done['state']['global_step'] != 750 or
        done['state']['consumed_examples'] != 3000):
        raise ValueError('需要独立第三遍末权重，750更新、3000记录暴露')
    return cfg, directory/'latest', identity


def budget(method, model, stage):
    from ..resources import GPUBudget
    cfg = config_for(method, model)
    return GPUBudget(LEDGER, cfg['gpu_hours_cap'], cfg['session_wall_seconds'], f'{method}:{model}:{stage}')


def evaluation_binding(method, model, split):
    gc, gp, gb = baseline.completed_model('v3', model, 'generate')
    vc, vp, vb = completed_model(method, model)
    base = read_json(ROOT/f'results/v3/{model}/{split}/binding.json')
    def files(path):
        return {k:v for k,v in read_json(path/'checkpoint.json')['files'].items() if k!='training_state.pt'}
    if base['G'] != gb['fingerprint'] or base['G_files'] != files(gp):
        raise ValueError('baseline v3同分区的生成来源不一致')
    payload = dict(method=method, model=model, split=split, G=gb['fingerprint'], V=vb['fingerprint'],
                   G_files=files(gp), V_files=files(vp), dataset=sha256(MANIFEST),
                   baseline_evaluation=base['fingerprint'],
                   sources={str(p.relative_to(ROOT)):sha256(p) for p in source_files()},
                   protocol='G60_C140_shared_invalid80_four_routes_one_attempt')
    # G/修复保留256 token配置，禁止被V的64 token配置覆盖。
    return {**gc, 'method':method}, vc, {'fingerprint':digest(payload), **payload}, gp, vp
