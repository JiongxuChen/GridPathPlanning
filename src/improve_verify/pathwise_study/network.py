"""无tracker：格式输入、独立神经坐标头与同一个pathwise诊断目标。"""
import time
import torch

from baseline.planning.protocol import ACTION_MARKER, END_MARKER, TAGS, actions_of, aggregate
from baseline.planning.model import collate
from baseline.common.format_prompt import render
from improve_verify.coordinate_heads.targets import coordinate_targets
from improve_verify.coordinate_heads.objective import coordinate_loss
from improve_verify.pathwise_tracker.objective import diagnostic_loss
from improve_verify.coordinate_heads.model import MultitaskVerifier
from baseline.common.inference import Prediction, autocast_context


def feature(tokenizer, grid, candidate, limit, labels=None):
    if (grid.rows, grid.cols) != (6, 6):
        raise ValueError('坐标辅助头固定6×6')
    actions = actions_of(candidate)
    ids = tokenizer(render(grid, actions, 'format'), truncation=False)['input_ids']
    if len(ids) > limit:
        raise ValueError('输入超长，拒绝截断')
    marker, end = (tokenizer.convert_tokens_to_ids(x) for x in (ACTION_MARKER, END_MARKER))
    positions = [i for i, token in enumerate(ids) if token in (marker, end)]
    if len(positions) != len(actions)+1 or ids[positions[-1]] != end:
        raise ValueError('动作/END保留标记不匹配')
    result = {'input_ids': ids, 'positions': positions, 'kinds': [0]*len(actions)+[1]}
    if labels is not None:
        result['labels'] = list(labels)
        result.update(coordinate_targets(grid, actions, labels))
    return result


def losses(output, labels, rows, cols, hard_clean_weight=.25):
    primary, parts = diagnostic_loss(output['logits'], labels, hard_clean_weight)
    coordinate = coordinate_loss(output['row_logits'], output['col_logits'], rows, cols)
    return primary + .5*coordinate, {**parts, 'diagnostic_loss': primary, 'coordinate_loss': coordinate}


def structured_update(model, optimizer, scheduler, features, tokenizer, cfg):
    model.train(); optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    inputs, labels = collate(features, tokenizer.pad_token_id, device)
    rows, cols = torch.full_like(labels, -100), torch.full_like(labels, -100)
    for i, f in enumerate(features):
        n = len(f['positions'])
        rows[i, :n] = torch.tensor(f['row_labels'], device=device)
        cols[i, :n] = torch.tensor(f['col_labels'], device=device)
    with autocast_context(device, cfg['precision']):
        loss, parts = losses(model(**inputs), labels, rows, cols, cfg['hard_clean_weight'])
    if not torch.isfinite(loss):
        raise FloatingPointError('pathwise无tracker损失非有限')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step(); scheduler.step()
    return {'loss': float(loss.detach()), **{k: float(v.detach()) for k, v in parts.items()},
            'grad_norm': float(norm), 'learning_rate': scheduler.get_last_lr()[0]}


class Verifier:
    """预测阶段不调用目标构造、执行器或位移累加函数。"""
    def __init__(self, model, tokenizer, cfg, resource=None):
        self.model, self.tokenizer, self.cfg, self.resource = model, tokenizer, cfg, resource
        self.calls = 0
        self.seconds = 0.

    def __call__(self, grid, candidate):
        if self.resource:
            self.resource.check(reserve_seconds=30)
        actions = actions_of(candidate)
        if len(actions) > self.cfg['max_plan_actions']:
            raise ValueError('候选动作超长，拒绝截断')
        f = feature(self.tokenizer, grid, actions, self.cfg['verify_source_tokens'])
        if set(f) != {'input_ids', 'positions', 'kinds'}:
            raise ValueError('预测输入不得包含坐标或空间真值')
        device = next(self.model.parameters()).device
        inputs, _ = collate([f], self.tokenizer.pad_token_id, device)
        self.model.eval()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode(), autocast_context(device, self.cfg['precision']):
            output = self.model(**inputs)
            if any(not torch.isfinite(x).all() for x in output.values()):
                raise FloatingPointError('神经验证分数非有限')
            logits = output['logits'][0].float()
            tags = logits.argmax(-1).tolist()
            detail = {'tags': tags, 'tag_names': [TAGS[t] for t in tags],
                'probabilities': logits.softmax(-1).cpu().tolist(), 'input_tokens': len(f['input_ids']),
                'coordinate_predictions': torch.stack((output['row_logits'][0].argmax(-1)-1,
                    output['col_logits'][0].argmax(-1)-1), -1).cpu().tolist(),
                'row_probabilities': output['row_logits'][0].float().softmax(-1).cpu().tolist(),
                'col_probabilities': output['col_logits'][0].float().softmax(-1).cpu().tolist(),
                'coordinate_source': 'independent_neural_coordinate_heads', 'tracker': False,
                'computed_state_in_input': False, 'executor_used': False,
                'feedback_source': 'language_model_pathwise_no_tracker'}
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        self.calls += 1; self.seconds += time.perf_counter()-start
        return Prediction(aggregate(tags, len(actions)), 0), detail
