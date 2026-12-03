"""新校准消融接入原有v3全部指标、共享候选与四路修复。"""
from contextlib import contextmanager
import time
from ..baseline_v3 import evaluation
from ..baseline_v3.data import ROOT, MANIFEST, SPLITS, load
from ..training_config import read_json, write_json, sha256, model_keys
from ..experiments.data import canonical_row
from ..experiments.verifiers import validate as validate_structured
from ..planning import protocol
from ..planning.verification import metrics
from ..verify_levels.representation import render
from ..coordinate_verifier.targets import coordinate_metrics
from . import variant_for
from . import config


def freeze_development(method, write=True, models=None):
    v = variant_for(method)
    total = read_json(ROOT / f'results/{v.backend}/summary_dev.json')
    if not total['complete'] or (models is not None and set(models) != set(total['models'])):
        raise ValueError('先完成所选模型开发评价')
    lock = ROOT / 'configs/v3/primary_model.json'
    if read_json(lock)['selected']['model'] != 't5_base':
        raise ValueError('Part2主模型固定T5-base')
    value = {'method': v.backend, 'selected': {'model': 't5_base'},
        'candidates': [{'model': m, 'dev_fingerprint': total['models'][m]['fingerprint']}
            for m in model_keys() if m in total['models']], 'baseline_dev_selection': sha256(lock),
        'selection': '固定T5-base；其他模型补充；全部消融报告；无性能门槛'}
    path = ROOT / f'configs/{v.backend}/primary_model.json'
    if write:
        if path.exists() and read_json(path) != value and (ROOT / f'manifests/test_usage_{v.backend}.json').exists():
            raise ValueError('测试开始后不得改变开发身份或模型集合')
        write_json(path, value)
    return value


def enrich_report(base_report, model, cfg, data, split, cases, fixed, binding, ledger):
    v = variant_for(cfg['method'])
    if v.tracker:
        from ..verify_multitask_tracker.runtime import enrich_report as tracker_report
        result = tracker_report(base_report, model, cfg, data, split, cases, fixed, binding, ledger)
    else:
        result = base_report(model, cfg, data, split, cases, fixed, binding, ledger)
    by_id = {c['sample_id']: c for c in cases}
    panels = {'fixed_C140': (data[split + '_verify'], fixed)}
    for name, key in [('generated_G60', 'generate'), ('controlled_C_invalid80', 'repair_seeds')]:
        selected = [by_id[r['sample_id']] for r in data[split + '_' + key]]
        rows = [canonical_row({**r, 'task': 'VERIFY', 'candidate_plan': protocol.actions_of(c['initial']['text'])})
            for r, c in zip(data[split + '_' + key], selected, strict=True)]
        panels[name] = rows, selected
    before, after = {}, {}
    for panel, (rows, selected) in panels.items():
        after[panel] = metrics(rows, [c['self_verification'] for c in selected])
        raw = []
        for row, case in zip(rows, selected, strict=True):
            detail = case['self_verification']['detail']
            failure = case['self_verification']['prediction']['failure']
            tags = detail.get('precalibration_tags', [])
            raw.append({'prediction': {'text': protocol.aggregate(tags, len(row['candidate_plan']))
                if failure is None else '', 'failure': failure}, 'detail': {'tags': tags}})
        before[panel] = metrics(rows, raw)
    result['structured_verifier_diagnostics'] = after['fixed_C140']
    result['derived_verifier_diagnostics'] = {k: x for k, x in after.items() if k != 'fixed_C140'}
    result['auxiliary_coordinate_metrics'] = {p: coordinate_metrics(r, c) for p, (r, c) in panels.items()}
    result['weight_lineage'] = {'source_training_method': v.source, 'source_V_training_fingerprint': binding['source_V'],
        'calibration_fingerprint': binding['calibration_fingerprint'], 'new_training_updates': 0,
        'source_V_updates': 750, 'source_V_record_exposures': 3000}
    result['multitask_study'] = {'method': v.name, 'variant': v.key, 'tracker': v.tracker,
        'coordinate_weight': v.coordinate_weight, 'calibrated': True}
    result['multitask_model'] = {**result.get('multitask_model', {}), 'auxiliary_weight': v.coordinate_weight,
        'coordinate_source_in_prediction': 'learned_displacement_recurrence' if v.tracker else 'neural_heads',
        'computed_state_in_input': False, 'executor_used_in_model_prediction': False}
    result['decision_calibration'] = {'biases': cfg['calibration_biases'], 'parameters': 4,
        'fit_split': 'dev', 'test_used_to_fit': False, 'new_prompt_information': False,
        'T5_logits_retained': True, 'fixed_after_development': True}
    result['precalibration_diagnostics'] = before
    result['research_protocol'] = {'tests_previously_inspected': True, 'fresh_blind_test': False,
        'checkpoint_selection': 'fixed_third_epoch_latest'}
    return result


@contextmanager
def active(method):
    original_report = evaluation.report_for
    changes = [(protocol, 'render', lambda grid, candidate: render(grid, candidate, 'format')),
        (evaluation, 'prompt', lambda method, grid, candidate: render(grid, candidate, 'format')),
        (evaluation, 'validate', lambda method, candidate, pred, detail:
            validate_structured('structured_v3', candidate, pred, detail)),
        (evaluation, 'evaluation_binding', config.evaluation_binding),
        (evaluation, 'select_primary', freeze_development),
        (evaluation, 'report_for', lambda *args: enrich_report(original_report, *args))]
    originals = [(module, field, getattr(module, field)) for module, field, _ in changes]
    try:
        for module, field, value in changes:
            setattr(module, field, value)
        yield
    finally:
        for module, field, value in reversed(originals):
            setattr(module, field, value)


def run(method, model, split='dev'):
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from ..training_helpers import require_gpu, seed_everything
    from ..evaluation import Predictor
    from .model import FrozenCalibratedNetwork
    from .verification import Verifier
    v = variant_for(method)
    if split not in SPLITS:
        raise ValueError('未知分区')
    if split != 'dev':
        lock = ROOT / f'configs/{v.backend}/primary_model.json'
        if not lock.exists() or read_json(lock) != freeze_development(v.key, False):
            raise ValueError('先完成并冻结所选模型开发评价')
        if model not in {c['model'] for c in read_json(lock)['candidates']}:
            raise ValueError('模型不在开发冻结集合内')
    cfg, vcfg, binding, gpath, vpath = config.evaluation_binding(v.key, model, split)
    directory = evaluation.directory_for(v.backend, model, split)
    if (directory / 'binding.json').exists() and read_json(directory / 'binding.json') != binding:
        raise ValueError('不得复用不同校准或权重的记录')
    write_json(directory / 'binding.json', binding)
    if (directory / 'summary.json').exists():
        return read_json(directory / 'summary.json')
    if split != 'dev':
        p = ROOT / f'manifests/test_usage_{v.backend}.json'
        value = {'method': v.backend, 'dataset': sha256(MANIFEST),
            'dev_selection': sha256(ROOT / f'configs/{v.backend}/primary_model.json')}
        if p.exists() and read_json(p) != value:
            raise ValueError('测试已开始，数据及开发冻结不得改变')
        write_json(p, value)
    require_gpu(cfg)
    with config.budget(v.key, model, split) as resource, active(v.key):
        seed_everything(42)
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        gt = AutoTokenizer.from_pretrained(gpath, local_files_only=True)
        vt = AutoTokenizer.from_pretrained(vpath, local_files_only=True)
        gn = AutoModelForSeq2SeqLM.from_pretrained(gpath, local_files_only=True).to('cuda').eval()
        if v.tracker:
            from ..verify_multitask_tracker.model import TrackerVerifier as Network
        else:
            from ..coordinate_verifier.model import MultitaskVerifier as Network
        vn = FrozenCalibratedNetwork(Network.from_pretrained(vpath, local_files_only=True).to('cuda'),
            vcfg['calibration_biases']).eval()
        g = Predictor(gn, gt, cfg, resource, directory / 'generate_cache')
        verifier = Verifier(vn, vt, vcfg, resource, directory / 'verify_cache')
        data = load([split + '_' + k for k in ('generate', 'verify', 'repair_seeds', 'samples', 'records')])
        result = evaluation.evaluate_with_predictors(model, cfg, data, split, g, verifier, directory, binding)
        result['performance'] = {'seconds': time.perf_counter() - began,
            'actual_generate_calls': g.calls, 'actual_verify_calls': verifier.calls,
            'cache_hits': g.hits + verifier.hits, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_policy': 'reset_before_each_method_model_split'}
        write_json(directory / 'summary.json', result)
    return result
