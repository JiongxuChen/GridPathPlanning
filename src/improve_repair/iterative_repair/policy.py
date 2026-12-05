"""仅由模型证据推进搜索；真值评分在整条路线确定后进行。"""
from dataclasses import asdict
from improve_repair.iterative_repair import VARIANTS, STRATEGIES, FEEDBACK
from improve_repair.action_decoding.prefix import repair_prefix
from improve_repair.action_decoding.selection import choose, valid_score
from baseline.common.metrics import parse_verification_label
from baseline.common.inference import Prediction


def key(prediction):
    return (' '.join(prediction['text'].lower().split()), prediction['failure'])


def verification(prediction, detail):
    return dict(prediction=asdict(prediction), effective_label=prediction.text if prediction.failure is None else '', detail=detail)


def run_route(grid, initial, initial_verification, initial_executor_label, selector,
              strategy, feedback_source, variant, predict, verify, executor_feedback):
    """executor_feedback仅显式executor分支可调用；输入不含任何评分字段。"""
    if strategy not in STRATEGIES or feedback_source not in FEEDBACK or variant not in VARIANTS:
        raise ValueError('未知修复协议')
    if selector not in ('model', 'model_keep'):
        raise ValueError('未知选择器')
    rounds_limit, k = VARIANTS[variant]
    current = dict(prediction=initial, verification=initial_verification)
    visited = {key(initial)}
    candidates, rounds = [], []
    final_index = None
    final_prediction = initial
    stop = 'round_limit'
    for number in range(1, rounds_limit + 1):
        label = (current['verification']['effective_label'] if feedback_source == 'self' else
                 initial_executor_label if number == 1 else executor_feedback(Prediction(**current['prediction'])))
        parsed = parse_verification_label(label)
        if parsed is None or parsed.valid:
            stop = 'verification_format_failure' if parsed is None else 'feedback_valid'
            break
        captured, requests = [], []
        def proposal(prompt, **kwargs):
            values = predict(prompt, num_candidates=k, **kwargs)
            if len(values) != k:
                raise ValueError('候选数改变，禁止补采样')
            captured.extend(values)
            requests.append(dict(prompt=prompt, options={**kwargs, 'num_candidates': k}))
            return values[0]
        fallback, detail = repair_prefix(grid, Prediction(**current['prediction']), label,
                                        'grammar' if strategy == 'grammar' else 'avoid', proposal, 72)
        if len(requests) > 1:
            raise ValueError('每轮最多一次生成')
        proposals = [(Prediction(' '.join(detail['prefix'] + p.text.lower().split()),
                                  p.generated_tokens, p.failure), 'neural') for p in captured]
        if not proposals and detail['status'] == 'empty_suffix_at_goal':
            proposals = [(fallback, 'empty_suffix')]
        pool = []
        for pred, origin in proposals:
            vp, vd = verify(grid, pred.text) if pred.failure is None else (
                Prediction('', 0, 'candidate_generation_failure'), {'probabilities': []})
            candidate = dict(index=len(candidates), round=number, origin=origin,
                             prediction=asdict(pred), verification=verification(vp, vd))
            candidates.append(candidate)
            pool.append(candidate)
        # 决策只接收未评分的模型证据。
        final_index = choose(candidates, initial_verification, selector == 'model_keep') if candidates else None
        final_prediction = candidates[final_index]['prediction'] if final_index is not None else initial
        fresh = [c for c in pool if key(c['prediction']) not in visited]
        for c in pool:
            visited.add(key(c['prediction']))
        working_index = choose(fresh, initial_verification, False) if fresh else None
        entry = dict(number=number, input_prediction=current['prediction'], feedback=label,
                     detail=detail, request=requests[0] if requests else None,
                     candidate_indices=[c['index'] for c in pool],
                     new_path_count=len({key(c['prediction']) for c in fresh}),
                     working_index=working_index, final_index=final_index,
                     final_prediction=final_prediction)
        rounds.append(entry)
        if not pool:
            stop = detail['status']
            break
        if working_index is None:
            stop = 'no_new_usable_candidate'
            break
        current = candidates[working_index]
        if feedback_source == 'self':
            working_label = parse_verification_label(current['verification']['effective_label'])
            if working_label is not None and working_label.valid:
                stop = 'feedback_valid'
                break
        # 下一轮使用新working候选，即使它仍invalid；最终输出始终独立保守选择。
    if len(candidates) > rounds_limit * k:
        raise AssertionError('候选预算超出当前配置上限')
    selected = candidates[final_index] if final_index is not None else None
    return dict(variant=variant, strategy=strategy, feedback_source=feedback_source,
                selector=selector, rounds=rounds, candidates=candidates,
                prediction=final_prediction, final_index=final_index, stop_reason=stop,
                detail=dict(status='original_preserved' if selected is None else
                            'empty_suffix_at_goal' if selected['origin']=='empty_suffix' else 'prefix_regeneration',
                            model_calls=sum(r['request'] is not None for r in rounds),
                            selected_round=selected['round'] if selected else 0,
                            candidate_count=len(candidates),
                            logical_candidate_verify_calls=sum(c['prediction']['failure'] is None for c in candidates)))
