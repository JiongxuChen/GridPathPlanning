"""统一研究索引、标准CSV及严格同候选的主线/消融比较。"""
import csv
import io
import os
from ..training_config import read_json, write_json, sha256
from ..verify_v3.reporting import verify_pair
from . import METHOD, variant_for
from .config import ROOT, STUDY


def index(variants, models):
    """仅创建轻量导航；保留原报告的method、fingerprint和全部数值。"""
    entries = {}
    for key in variants:
        v = variant_for(key)
        target = ROOT / 'results' / v.backend
        link = STUDY / 'variants' / key
        link.parent.mkdir(parents=True, exist_ok=True)
        relative = os.path.relpath(target, link.parent)
        if link.is_symlink():
            if os.readlink(link) != relative:
                raise ValueError('已有导航指向不同后端')
        elif link.exists():
            raise ValueError('研究导航不得覆盖真实目录')
        else:
            link.symlink_to(relative, target_is_directory=True)
        entries[key] = {'method': v.name, 'backend_method': v.backend, 'source_method': v.source,
            'tracker': v.tracker, 'calibrated': v.calibrated, 'coordinate_weight': v.coordinate_weight,
            'result_directory': str(target.relative_to(ROOT)),
            'source_checkpoints': {model: str(ROOT.joinpath('checkpoints',
                'improvement_verify_multitask_v2' if not v.tracker else v.source, model, 'verify').relative_to(ROOT))
                for model in models}}
    p = STUDY / 'index.json'
    old = read_json(p).get('variants', {}) if p.exists() else {}
    write_json(p, {'method': METHOD, 'baseline': 'v3', 'variants': {**old, **entries},
        'identity_policy': '统一展示名称；冻结后端的源码/训练/评价指纹不改写，兼容v2路径不挪用'})
    return entries


def summarize(variants, models, split, require_complete=False):
    entries = index(variants, models)
    selected, verification, paths, coordinates = {}, [], [], []
    for key in variants:
        v = variant_for(key)
        selected[key] = {**entries[key], 'models': {}, 'missing_models': []}
        for model in models:
            p = ROOT / f'results/{v.backend}/{model}/{split}/summary.json'
            if not p.exists():
                selected[key]['missing_models'].append(model)
                continue
            report = read_json(p)
            if (report['method'], report['model'], report['split']) != (v.backend, model, split):
                raise ValueError('比较报告身份不符')
            if report['panel_sizes']['fixed_verification'] != 140 or report['panel_sizes']['controlled_repair_candidates'] != 80:
                raise ValueError('只能比较baseline v3的C140与无效80，不能混入v2成绩')
            if read_json(ROOT / f'results/{v.backend}/review_{split}.json')['status'] != 'passed':
                raise ValueError('先完成各配置CPU重放')
            verify_pair(ROOT / f'results/v3/{model}/{split}', p.parent)
            selected[key]['models'][model] = {'source_summary': str(p.relative_to(ROOT)),
                'source_sha256': sha256(p), 'report': report}
            for panel, value in {'fixed_C140': report['fixed_verification']['self'],
                'generated_G60': report['panels']['generated']['verification']['self'],
                'controlled_invalid80': report['panels']['controlled_repair']['verification']['self']}.items():
                verification.append({'method': v.name, 'variant': key, 'model': model, 'panel': panel, **value})
            for panel, body in report['panels'].items():
                paths.append({'method': v.name, 'variant': key, 'model': model, 'panel': panel,
                    'verifier': 'offline', 'repair': 'direct', **body['direct']})
                for verifier, route in body['feedback_routes'].items():
                    for repair, scores in route['repairs'].items():
                        paths.append({'method': v.name, 'variant': key, 'model': model,
                            'panel': panel, 'verifier': verifier, 'repair': repair, **scores})
            for panel, scores in report.get('auxiliary_coordinate_metrics', {}).items():
                coordinates.append({'method': v.name, 'variant': key, 'model': model, 'panel': panel, **scores})
    complete = all(not x['missing_models'] for x in selected.values())
    if require_complete and not complete:
        raise ValueError('所选消融尚未全部完成；不以主线结果冒充未运行消融')
    result = {'method': METHOD, 'baseline': 'v3', 'split': split, 'complete': complete,
        'requested_models': list(models), 'requested_variants': list(variants), 'variants': selected,
        'same_G_and_executor_outputs': True, 'fresh_blind_test': False,
        'tracker_ablation_scope': '整个递推/空间模块及静态数值通道；不是只去掉一次cumsum'}
    # 只读复核，不重写任何已完成后端的比较文件。
    for key in variants:
        v = variant_for(key)
        for model in selected[key]['models']:
            original = ROOT / f'results/{v.source}/{model}/{split}'
            directory = ROOT / f'results/{v.backend}/{model}/{split}'
            if not original.exists():
                continue  # 新机器只需源dev，测试不要求额外跑未校准源网络。
            for folder in ('cases', 'verification_cases'):
                for p in (directory / folder).glob('*.json'):
                    a, b = read_json(original / folder / p.name), read_json(p)
                    if a['self_verification']['prompt'] != b['self_verification']['prompt']:
                        raise ValueError('校准前后输入文本改变')
                    if v.calibrated:
                        raw = b['self_verification']['detail']
                        if raw.get('precalibration_probabilities') != a['self_verification']['detail']['probabilities']:
                            raise ValueError('校准前神经分数未复现源模型')
                    elif key == 'no_calibration':
                        if (a['self_verification']['prediction'] != b['self_verification']['prediction']
                            or a.get('outcomes') != b.get('outcomes')):
                            raise ValueError('零偏置未复现原网络诊断和四路修复')
    write_json(STUDY / f'summary_{split}.json', result)
    for name, rows in [('verification', verification), ('metrics', paths), ('coordinates', coordinates)]:
        fields = ['method', 'variant', 'model', 'panel'] + sorted({k for row in rows for k, value in row.items()
            if k not in ('method', 'variant', 'model', 'panel') and not isinstance(value, (dict, list))})
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: value for k, value in row.items() if k in fields})
        (STUDY / f'{name}_{split}.csv').write_text(stream.getvalue())
    return {'method': METHOD, 'split': split, 'complete': complete,
        'status': {k: 'complete' if not value['missing_models'] else 'pending' for k, value in selected.items()},
        'directory': str(STUDY.relative_to(ROOT))}
