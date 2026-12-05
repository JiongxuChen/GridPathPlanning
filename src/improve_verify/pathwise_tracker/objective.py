"""二元结论平衡＋最难合法位置监督；不增加训练记录或输入事实。"""
import torch
import torch.nn.functional as F

from improve_verify.coordinate_heads.objective import coordinate_loss
from improve_verify.tracker_components.objective import binary_loss
from improve_verify.tracker_components.features import collate
from baseline.common.inference import autocast_context


def diagnostic_loss(logits, labels, hard_clean_weight=0.25):
    """V中valid/invalid各500，四种invalid各125；决定位置等权即分层平衡。

    首错后、padding不参与。合法位置包括有效记录的END；max误报margin
    经softplus惩罚，避免一个危险位置被路径均值掩盖。没有合法位置时该项为0。
    """
    ce = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                         ignore_index=-100, reduction='none').reshape(labels.shape)
    paths, prefixes, decisions, hardest = [], [], [], []
    for scores, truth, values in zip(logits.float(), labels, ce, strict=True):
        indices = torch.nonzero(truth != -100).flatten()
        if not len(indices):
            raise ValueError('记录缺少监督')
        last = int(indices[-1])
        if indices.tolist() != list(range(last + 1)):
            raise ValueError('只允许连续合法前缀与决定位置监督')
        if int(truth[last]) not in (1, 2, 3, 4, 5) or bool((truth[:last] != 0).any()):
            raise ValueError('监督必须截至首错，或有效END')
        prefix = values[:last].mean() if last else scores.sum() * 0
        decision = values[last]  # valid与invalid不再使用0.4/1.6权重。
        # 空前缀为0，决定位置仍为0.5；不能让首步错误隐含获得双倍权重。
        base = .5 * (prefix + decision)
        clean = torch.nonzero((truth == 0) | (truth == 4)).flatten()
        margins = []
        for step in clean:
            if int(truth[step]) == 4:
                margins.append(scores[step, 5] - scores[step, 4])
            else:
                margins.append(scores[step, 1:4].max() - scores[step, 0])
        hard = F.softplus(torch.stack(margins).max()) if margins else scores.sum() * 0
        paths.append(base + hard_clean_weight * hard)
        prefixes.append(prefix); decisions.append(decision); hardest.append(hard)
    return torch.stack(paths).mean(), {
        'prefix_ce': torch.stack(prefixes).mean(),
        'decision_ce': torch.stack(decisions).mean(),
        'hard_clean_loss': torch.stack(hardest).mean(),
    }


def losses(output, labels, targets, cfg):
    primary, parts = diagnostic_loss(output['logits'], labels, cfg['hard_clean_weight'])
    coordinate = coordinate_loss(output['row_logits'], output['col_logits'],
                                 targets['row_labels'], targets['col_labels'])
    obstacle = binary_loss(output['obstacle_logits'], targets['obstacle_labels'])
    boundary = binary_loss(output['boundary_side_logits'], targets['boundary_side_labels'])
    total = primary + .5 * coordinate + .25 * (obstacle + boundary)
    return total, {**parts, 'diagnostic_loss': primary, 'coordinate_loss': coordinate,
                   'obstacle_loss': obstacle, 'boundary_loss': boundary}


def structured_update(model, optimizer, scheduler, features, tokenizer, cfg):
    model.train(); optimizer.zero_grad(set_to_none=True)
    inputs, labels, targets = collate(features, tokenizer.pad_token_id, next(model.parameters()).device)
    with autocast_context(next(model.parameters()).device, cfg['precision']):
        loss, parts = losses(model(**inputs), labels, targets, cfg)
    if not torch.isfinite(loss):
        raise FloatingPointError('路径一致性多任务损失非有限')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
    optimizer.step(); scheduler.step()
    return {'loss': float(loss.detach()), **{k: float(v.detach()) for k, v in parts.items()},
            'grad_norm': float(norm), 'learning_rate': scheduler.get_last_lr()[0]}

