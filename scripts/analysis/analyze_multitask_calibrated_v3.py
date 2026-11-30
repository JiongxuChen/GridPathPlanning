#!/usr/bin/env python3
"""CPU审计冻结校准结果；只读已有预测，不运行网络或改动拟合参数。"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from gridpath.training_config import read_json, write_json, digest, sha256
from gridpath.baseline_v3.data import load, SPLITS
from gridpath.experiments.data import canonical_row
from gridpath.planning.protocol import actions_of, aggregate
from gridpath.metrics import aggregate_verification_metrics, parse_verification_label
from gridpath.inference import Prediction, score_path
from gridpath.data_schema import grid_from_record
from gridpath.verify_v3.reporting import verify_pair
from gridpath.verify_multitask_tracker.preparation import source_integrity
from gridpath.verify_multitask_calibrated import METHOD, ABLATION, SOURCE
from gridpath.verify_multitask_calibrated import config
from gridpath.verify_multitask_calibrated.calibration import fit, decode_probabilities


def main():
    began = time.perf_counter()
    data = load()
    manifests = {m: config.completed_model(m, 't5_base')[2] for m in (METHOD, ABLATION)}
    records, identity = config.development_source('t5_base')
    assert fit(records) == manifests[METHOD]['calibration']
    for manifest in manifests.values():
        assert identity == manifest['source']
        assert digest(records) == manifest['development_records_digest']
    reports, paired, examples, hashes = {}, {}, {}, {}
    verification_n = path_n = source_n = zero_n = 0
    unchanged = ('coordinate_predictions', 'row_probabilities', 'col_probabilities',
                 'continuous_coordinate_predictions', 'obstacle_match_probabilities',
                 'boundary_probabilities', 'boundary_side_probabilities',
                 'learned_displacement_vectors')
    for split in SPLITS:
        reports[split], paired[split], examples[split] = {}, {}, []
        maps, fixed_maps = {}, {}
        for method in ('v3', 'improvement_verify_multitask_v3', SOURCE, ABLATION, METHOD):
            root = ROOT / f'results/{method}/t5_base/{split}'
            report = read_json(root / 'summary.json')
            hashes[str((root / 'summary.json').relative_to(ROOT))] = sha256(root / 'summary.json')
            maps[method] = {p.stem: read_json(p) for p in (root / 'cases').glob('*.json')}
            fixed_maps[method] = {p.stem: read_json(p) for p in (root / 'verification_cases').glob('*.json')}
            reports[split][method] = {
                'C140': report['fixed_verification']['self'],
                'G60': report['panels']['generated']['verification']['self'],
                'hard': report['fixed_hard_verification'],
                'coordinates': report.get('auxiliary_coordinate_metrics'),
                'repairs': {p: {v: b['feedback_routes'][v]['repairs'] for v in ('self', 'executor')}
                            for p, b in report['panels'].items()},
                'performance': report['performance'],
            }
            if method not in (METHOD, ABLATION):
                continue
            assert read_json(ROOT / f'results/{method}/review_{split}.json')['status'] == 'passed'
            assert report['record_budget']['independent_samples'] == 200
            assert report['record_budget']['planned_records'] == 820
            verify_pair(ROOT / f'results/v3/t5_base/{split}', root)
            rows_by_panel = {
                'fixed_C140': data[split + '_verify'],
                'generated_G60': [canonical_row({**row, 'task': 'VERIFY', 'candidate_plan':
                    actions_of(maps[method][row['sample_id']]['initial']['text'])})
                    for row in data[split + '_generate']],
            }
            for panel, rows in rows_by_panel.items():
                current = fixed_maps[method] if panel == 'fixed_C140' else maps[method]
                source = fixed_maps[SOURCE] if panel == 'fixed_C140' else maps[SOURCE]
                selected = [current[row['sample_id']] for row in rows]
                actual = aggregate_verification_metrics([r['target_text'] for r in rows],
                    [c['self_verification']['effective_label'] for c in selected])
                expected = report['fixed_verification']['self'] if panel == 'fixed_C140' else report['panels']['generated']['verification']['self']
                assert all(actual[k] == expected[k] for k in actual)
                verification_n += len(rows)
                for row, case in zip(rows, selected, strict=True):
                    old = source[row['sample_id']]
                    detail, old_detail = case['self_verification']['detail'], old['self_verification']['detail']
                    assert not detail['executor_used'] and not detail['computed_state_in_input'] and not detail['new_prompt_facts']
                    assert case['self_verification']['prompt'] == old['self_verification']['prompt']
                    assert all(detail[k] == old_detail[k] for k in unchanged)
                    assert detail['precalibration_probabilities'] == old_detail['probabilities']
                    assert detail['precalibration_tags'] == old_detail['tags']
                    assert aggregate(detail['tags'], len(row['candidate_plan'])) == case['self_verification']['effective_label']
                    assert decode_probabilities(detail['precalibration_probabilities'],
                        manifests[method]['calibration']['biases']) == detail['tags']
                    source_n += 1
                    if method == ABLATION:
                        assert case['self_verification']['effective_label'] == old['self_verification']['effective_label']
                        assert case['self_verification']['prediction'] == old['self_verification']['prediction']
                        zero_n += 1
                    if method == METHOD:
                        truth = parse_verification_label(row['target_text'])
                        pred = parse_verification_label(case['self_verification']['effective_label'])
                        if (truth != pred and (panel == 'generated_G60' or not truth.valid)) or row['sample_id'] == 'sample_e28bb52ca141914010b1ac56':
                            examples[split].append({'panel': panel, 'sample_id': row['sample_id'],
                                'truth': row['target_text'], 'before': old['self_verification']['effective_label'],
                                'after': case['self_verification']['effective_label'],
                                'candidate': row['candidate_plan'], 'grid': {
                                    'start': grid_from_record(row).start,
                                    'goal': grid_from_record(row).goal,
                                    'obstacles': sorted(grid_from_record(row).obstacles)},
                                'after_repairs': {k: v['success'] for k, v in maps[method][row['sample_id']]['outcomes'].items()},
                                'before_repairs': {k: v['success'] for k, v in maps[SOURCE][row['sample_id']]['outcomes'].items()}})
            for row in data[split + '_generate'] + data[split + '_repair_seeds']:
                case = maps[method][row['sample_id']]
                if method == ABLATION:
                    assert case['outcomes'] == maps[SOURCE][row['sample_id']]['outcomes']
                for branch in ['initial'] + list(case['outcomes']):
                    pred = case['initial'] if branch == 'initial' else case['outcomes'][branch]['prediction']
                    saved = case['initial_scoring'] if branch == 'initial' else case['outcomes'][branch]['scoring']
                    _, score = score_path(row, Prediction(**pred), 72)
                    assert json.loads(json.dumps(score)) == saved
                    path_n += 1
        for panel, key in (('G60', 'generate'), ('invalid80', 'repair_seeds')):
            paired[split][panel] = {}
            rows = data[split + '_' + key]
            for branch in ('self_prompt', 'self_prefix', 'executor_prompt', 'executor_prefix'):
                gains, losses, types = [], [], {}
                for row in rows:
                    sid = row['sample_id']
                    a, b = maps[METHOD][sid], maps[SOURCE][sid]
                    reason = parse_verification_label(a['executor_feedback']).reason
                    name = reason.value if reason else 'valid'
                    types.setdefault(name, Counter())
                    types[name]['count'] += 1
                    for label, case in (('before', b), ('after', a)):
                        types[name][label] += int(case['outcomes'][branch]['success'])
                    if a['outcomes'][branch]['success'] and not b['outcomes'][branch]['success']: gains.append(sid)
                    if b['outcomes'][branch]['success'] and not a['outcomes'][branch]['success']: losses.append(sid)
                paired[split][panel][branch] = {'gains': gains, 'losses': losses,
                    'net': len(gains) - len(losses), 'by_truth': {k: dict(v) for k, v in types.items()}}
    ledger = read_json(config.LEDGER)['entries']
    sessions = [e for e in ledger if METHOD in e['label'] or ABLATION in e['label']]
    result = {'status': 'passed', 'gpu_calls': 0, 'calibration_dev_replay_exact': True,
        'verification_predictions_recomputed': verification_n, 'path_scores_recomputed': path_n,
        'unchanged_source_predictions_checked': source_n, 'zero_bias_diagnoses_reproduced': zero_n,
        'existing_source_integrity': source_integrity(),
        'calibration': manifests[METHOD]['calibration'], 'metrics': reports,
        'paired': paired, 'examples': examples,
        'resources': {'sessions': sessions, 'new_gpu_seconds': sum(e['wall_seconds'] for e in sessions),
            'project_gpu_hours': sum(e['wall_seconds'] for e in ledger) / 3600,
            'performance': {m: {s: reports[s][m]['performance'] for s in SPLITS} for m in (METHOD, ABLATION)}},
        'summary_sha256': hashes, 'cpu_seconds': time.perf_counter() - began}
    write_json(ROOT / f'results/{METHOD}/analysis.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'gpu_calls', 'calibration_dev_replay_exact',
        'verification_predictions_recomputed', 'path_scores_recomputed',
        'unchanged_source_predictions_checked', 'zero_bias_diagnoses_reproduced',
        'existing_source_integrity', 'cpu_seconds')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
