"""作用域适配通用训练器及v3评价器；所有替换在退出时恢复。"""
from contextlib import contextmanager
from ..training_config import read_json, write_json, sha256, model_keys
from ..baseline_v3.data import ROOT, MANIFEST, SPLITS, load
from ..baseline_v3 import evaluation
from ..planning import protocol
from ..verify_levels.representation import render
from . import config


@contextmanager
def replace(changes):
    originals = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in reversed(originals):
            setattr(module, name, value)


@contextmanager
def network_scope():
    from ..planning import model, verification
    from . import model as custom
    with replace([(model, 'StepVerifier', custom.SetStepVerifier),
                  (model, 'collate', custom.collate), (protocol, 'feature', custom.feature),
                  (verification, 'feature', custom.feature), (verification, 'collate', custom.collate)]):
        yield


def train(model, pilot=False):
    from ..experiments import training
    cfg = config.config_for(config.METHOD, model)
    directory = ROOT/cfg['run_directory']
    if (directory/'completed.json').exists():
        config.completed_model(config.METHOD, model)
        return {'status':'reused_complete', 'new_training_updates':0,
                **read_json(directory/'completed.json')}
    with network_scope(), replace([(training, 'binding_for', config.binding_for),
                                   (training, 'budget', config.budget)]):
        return training.run(config.METHOD, model, 'verify', pilot=pilot)


def freeze_development(method, write=True, models=None):
    total = read_json(ROOT/f'results/{method}/summary_dev.json')
    if not total['complete'] or (models is not None and set(models)!=set(total['models'])):
        raise ValueError('先完成同一模型集合开发评价，无性能门槛')
    baseline = read_json(ROOT/'configs/v3/primary_model.json')
    if baseline['selected']['model'] != 't5_base':
        raise ValueError('Part 2主线固定T5-base')
    result = {'method':method, 'selected':{'model':'t5_base'},
              'candidates':[{'model':m, 'dev_fingerprint':total['models'][m]['fingerprint']}
                            for m in model_keys() if m in total['models']],
              'selection':'固定主线和末遍权重；无门槛、无校准、无测试选模'}
    path = ROOT/f'configs/{method}/primary_model.json'
    if write:
        if path.exists() and read_json(path)!=result and (ROOT/f'manifests/test_usage_{method}.json').exists():
            raise ValueError('测试开始后不得更改开发身份或模型集合')
        write_json(path, result)
    return result


def enrich_report(base_report, model, cfg, data, split, cases, fixed, binding, ledger):
    from ..planning.verification import metrics
    from ..experiments.data import canonical_row
    report = base_report(model, cfg, data, split, cases, fixed, binding, ledger)
    by_id = {c['sample_id']:c for c in cases}
    report['structured_verifier_diagnostics'] = metrics(data[split+'_verify'], [
        c['self_verification'] for c in fixed])
    report['derived_verifier_diagnostics'] = {}
    for panel, key in [('generated_G60','generate'), ('controlled_C_invalid80','repair_seeds')]:
        selected = [by_id[r['sample_id']] for r in data[split+'_'+key]]
        rows = [canonical_row({**r, 'task':'VERIFY', 'candidate_plan':protocol.actions_of(c['initial']['text'])})
                for r,c in zip(data[split+'_'+key], selected, strict=True)]
        report['derived_verifier_diagnostics'][panel] = metrics(rows, [c['self_verification'] for c in selected])
    report['state_tracking'] = dict(level='relation_set', number=5,
        title='关系辅助＋可学习集合融合', design='relation_branch_architecture_extension',
        text_identical_to='improvement_verify_relation_v3', numeric_offset_set=True,
        geometric_rule_facts_precomputed=False, unchecked_states_computed=True,
        executor_used_in_model_prediction=False, calibration='none', decoder='argmax')
    report['weight_lineage'] = dict(V_training_method=config.METHOD, V_training_fingerprint=binding['V'],
                                    G_source='baseline_v3', V_records=1000, V_epochs=3, training_overlay='none')
    report['representation_lengths'] = {}
    for name, selected in [('fixed_C140', fixed), ('generated_G60', [by_id[r['sample_id']] for r in data[split+'_generate']])]:
        lengths = [c['self_verification']['detail']['input_tokens'] for c in selected
                   if 'input_tokens' in c['self_verification']['detail']]
        report['representation_lengths'][name] = dict(count=len(selected),
            accepted_with_token_count=len(lengths), max_tokens=max(lengths,default=None),
            mean_tokens=sum(lengths)/len(lengths) if lengths else None,
            interface_failure_count=sum(c['self_verification']['prediction']['failure'] is not None for c in selected))
    return report


@contextmanager
def active():
    from ..experiments.verifiers import validate
    original = evaluation.report_for
    with replace([(evaluation, 'prompt', lambda method,grid,candidate:render(grid,candidate,'relation')),
                  (evaluation, 'validate', lambda method,candidate,pred,detail:validate('structured_v3',candidate,pred,detail)),
                  (evaluation, 'evaluation_binding', config.evaluation_binding),
                  (evaluation, 'select_primary', freeze_development),
                  (evaluation, 'report_for', lambda *args:enrich_report(original,*args))]):
        yield


def run(model, split='dev'):
    import time
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    from ..training_helpers import require_gpu, seed_everything
    from ..planning.verification import Verifier
    from ..evaluation import Predictor
    from .model import SetStepVerifier
    method = config.METHOD
    if split not in SPLITS:
        raise ValueError('未知分区')
    if split != 'dev':
        lock = read_json(ROOT/f'configs/{method}/primary_model.json')
        if lock != freeze_development(method, False) or model not in {c['model'] for c in lock['candidates']}:
            raise ValueError('先冻结同一模型集合的开发评价')
    cfg, vc, binding, gp, vp = config.evaluation_binding(method, model, split)
    directory = evaluation.directory_for(method, model, split)
    if (directory/'binding.json').exists() and read_json(directory/'binding.json') != binding:
        raise ValueError('不能复用不同来源的评价缓存')
    write_json(directory/'binding.json', binding)
    if (directory/'summary.json').exists():
        return read_json(directory/'summary.json')
    if split != 'dev':
        marker = ROOT/f'manifests/test_usage_{method}.json'
        value = dict(method=method, dataset=sha256(MANIFEST), dev_selection=sha256(ROOT/f'configs/{method}/primary_model.json'))
        if marker.exists() and read_json(marker)!=value:
            raise ValueError('测试数据或开发冻结发生变化')
        write_json(marker, value)
    require_gpu(cfg)
    with config.budget(method,model,split) as resource, active(), network_scope():
        seed_everything(42)
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        gt = AutoTokenizer.from_pretrained(gp, local_files_only=True)
        vt = AutoTokenizer.from_pretrained(vp, local_files_only=True)
        gn = AutoModelForSeq2SeqLM.from_pretrained(gp, local_files_only=True).to('cuda').eval()
        vn = SetStepVerifier.from_pretrained(vp, local_files_only=True).to('cuda').eval()
        g = Predictor(gn,gt,cfg,resource,directory/'generate_cache')
        v = Verifier(vn,vt,vc,resource,directory/'verify_cache')
        data = load([split+'_'+k for k in ('generate','verify','repair_seeds','records','samples')])
        report = evaluation.evaluate_with_predictors(model,cfg,data,split,g,v,directory,binding)
        report['performance'] = dict(seconds=time.perf_counter()-began, actual_generate_calls=g.calls,
            actual_verify_calls=v.calls, cache_hits=g.hits+v.hits, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write_json(directory/'summary.json', report)
    return report
