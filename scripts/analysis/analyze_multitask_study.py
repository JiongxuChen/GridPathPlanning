#!/usr/bin/env python3
"""CPU重放多任务2×2消融；只读已冻结预测，不运行模型或覆盖校准。"""
import json
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
sys.path.insert(0, str(ROOT / 'src'))
from gridpath.baseline_v3.data import load, SPLITS
from gridpath.training_config import read_json, write_json, sha256
from gridpath.experiments.data import canonical_row
from gridpath.inference import Prediction, score_path
from gridpath.metrics import aggregate_verification_metrics, parse_verification_label
from gridpath.planning.protocol import actions_of, aggregate
from gridpath.verify_multitask_calibrated.calibration import decode_probabilities, fit
from gridpath.verify_multitask_tracker.preparation import source_integrity
from gridpath.multitask_study import DEFAULT_VARIANTS, variant_for
from gridpath.multitask_study import config
from gridpath.verify_v3.reporting import verify_pair


def main():
    began = time.perf_counter()
    data = load()
    cfg, _, manifest = config.completed_model('no_tracker', 't5_base')
    development, _ = config.development_source('no_tracker', 't5_base')
    assert fit(development) == manifest['calibration']
    from gridpath.verify_multitask_calibrated.config import completed_model
    completed_model('improvement_verify_multitask_calibrated_v3', 't5_base')
    completed_model('improvement_verify_multitask_zero_bias_v3', 't5_base')
    verification_n = path_n = raw_n = 0
    comparisons, hashes, new_performance = {}, {}, {}
    for split in SPLITS:
        summary = read_json(config.STUDY / f'summary_{split}.json')
        assert summary['complete'] and set(summary['variants']) == set(DEFAULT_VARIANTS)
        maps, fixed_maps = {}, {}
        for key in DEFAULT_VARIANTS:
            v = variant_for(key)
            directory = ROOT / f'results/{v.backend}/t5_base/{split}'
            report = read_json(directory / 'summary.json')
            assert summary['variants'][key]['models']['t5_base']['report'] == report
            assert read_json(ROOT / f'results/{v.backend}/review_{split}.json')['status'] == 'passed'
            assert report['record_budget']['independent_samples'] == 200
            assert report['record_budget']['planned_records'] == 820
            verify_pair(ROOT / f'results/v3/t5_base/{split}', directory)
            hashes[str((directory / 'summary.json').relative_to(ROOT))] = sha256(directory / 'summary.json')
            cases = maps[key] = {p.stem: read_json(p) for p in (directory / 'cases').glob('*.json')}
            fixed = fixed_maps[key] = {p.stem: read_json(p) for p in (directory / 'verification_cases').glob('*.json')}
            panels = {'C140': data[split + '_verify'], 'G60': [canonical_row({**row,
                'task': 'VERIFY', 'candidate_plan': actions_of(cases[row['sample_id']]['initial']['text'])})
                for row in data[split + '_generate']]}
            for panel, rows in panels.items():
                selected = fixed if panel == 'C140' else cases
                predictions = [selected[row['sample_id']]['self_verification']['effective_label'] for row in rows]
                actual = aggregate_verification_metrics([r['target_text'] for r in rows], predictions)
                expected = report['fixed_verification']['self'] if panel == 'C140' else report['panels']['generated']['verification']['self']
                assert all(actual[k] == expected[k] for k in actual)
                verification_n += len(rows)
                if key != 'no_tracker':
                    continue
                for row in rows:
                    case = selected[row['sample_id']]
                    detail = case['self_verification']['detail']
                    source = read_json(ROOT / f'results/{v.source}/t5_base/{split}/' /
                        ('verification_cases' if panel == 'C140' else 'cases') / f'{row["sample_id"]}.json')
                    original = source['self_verification']['detail']
                    assert case['self_verification']['prompt'] == source['self_verification']['prompt']
                    assert detail['precalibration_probabilities'] == original['probabilities']
                    assert detail['precalibration_tags'] == original['tags']
                    assert decode_probabilities(detail['precalibration_probabilities'], cfg['calibration_biases']) == detail['tags']
                    assert aggregate(detail['tags'], len(row['candidate_plan'])) == case['self_verification']['effective_label']
                    assert all(detail[k] == original[k] for k in ('coordinate_predictions', 'row_probabilities', 'col_probabilities'))
                    assert not detail['executor_used'] and not detail['computed_state_in_input']
                    assert not detail['new_prompt_facts'] and 'continuous_coordinate_predictions' not in detail
                    raw_n += 1
            for row in data[split + '_generate'] + data[split + '_repair_seeds']:
                case = cases[row['sample_id']]
                for branch in ['initial'] + list(case['outcomes']):
                    pred = case['initial'] if branch == 'initial' else case['outcomes'][branch]['prediction']
                    saved = case['initial_scoring'] if branch == 'initial' else case['outcomes'][branch]['scoring']
                    _, score = score_path(row, Prediction(**pred), 72)
                    assert json.loads(json.dumps(score)) == saved
                    path_n += 1
            if key == 'no_tracker':
                new_performance[split] = report['performance']
        comparisons[split] = {}
        for reference, current in [('no_tracker_no_calibration', 'no_tracker'), ('no_calibration', 'main'), ('no_tracker', 'main')]:
            pair = comparisons[split][reference + '_to_' + current] = {}
            for panel, suffix in [('G60', 'generate'), ('invalid80', 'repair_seeds')]:
                pair[panel] = {}
                for branch in ('self_prompt', 'self_prefix'):
                    gained, lost, types = [], [], {}
                    for row in data[split + '_' + suffix]:
                        sid = row['sample_id']
                        a, b = maps[reference][sid], maps[current][sid]
                        before, after = a['outcomes'][branch]['success'], b['outcomes'][branch]['success']
                        if after and not before: gained.append(sid)
                        if before and not after: lost.append(sid)
                        truth = parse_verification_label(a['executor_feedback'])
                        reason = 'valid' if truth.valid else truth.reason.value
                        counts = types.setdefault(reason, {'count': 0, 'before': 0, 'after': 0})
                        counts['count'] += 1; counts['before'] += before; counts['after'] += after
                    pair[panel][branch] = {'gained_ids': gained, 'lost_ids': lost, 'net': len(gained) - len(lost), 'by_truth': types}
    ledger = read_json(config.LEDGER)['entries']
    sessions = [e for e in ledger if e['label'].startswith(variant_for('no_tracker').backend + ':')]
    result = {'status': 'passed', 'GPU_calls': 0, 'verification_predictions_recomputed': verification_n,
        'path_scores_recomputed': path_n, 'raw_no_tracker_predictions_checked': raw_n,
        'development_bias_replay_exact': True, 'calibration': manifest['calibration'],
        'source_integrity': source_integrity(), 'paired': comparisons, 'summary_sha256': hashes,
        'resources': {'sessions': sessions, 'seconds_including_failed': sum(e['wall_seconds'] for e in sessions),
            'completed_seconds': sum(e['wall_seconds'] for e in sessions if e['status'] == 'complete'),
            'project_gpu_hours': sum(e['wall_seconds'] for e in ledger) / 3600, 'performance': new_performance},
        'cpu_seconds': time.perf_counter() - began}
    write_json(config.STUDY / 'analysis.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'GPU_calls', 'verification_predictions_recomputed',
        'path_scores_recomputed', 'raw_no_tracker_predictions_checked', 'development_bias_replay_exact',
        'source_integrity', 'cpu_seconds')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
