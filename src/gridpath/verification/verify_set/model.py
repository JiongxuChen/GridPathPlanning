"""参考参考实现作者 relational_set_v1；使用本项目固定关系文本和原始V1000。"""
import math
import torch
from torch import nn
from ..planning.model import StepVerifier, collate as base_collate
from ..planning.protocol import TAGS, actions_of, virtual_states, ACTION_MARKER, END_MARKER
from ..verify_levels.representation import render


def feature(tokenizer, grid, candidate, limit, labels=None):
    actions = actions_of(candidate)
    ids = tokenizer(render(grid, actions, 'relation'), truncation=False)['input_ids']
    if len(ids) > limit:
        raise ValueError(f'验证输入{len(ids)} token超过{limit}，拒绝截断')
    a, e = (tokenizer.convert_tokens_to_ids(x) for x in (ACTION_MARKER, END_MARKER))
    positions = [i for i, token in enumerate(ids) if token in (a, e)]
    if len(positions) != len(actions) + 1 or ids[positions[-1]] != e:
        raise ValueError('候选含保留标记或标记位置异常')
    states = virtual_states(grid.start, actions)
    offsets = [[[r - p[0], c - p[1]] for r, c in sorted(grid.obstacles)]
               for p in states[1:]] + [[]]
    result = dict(input_ids=ids, positions=positions, kinds=[0]*len(actions)+[1],
                  obstacle_offsets=offsets)
    if labels is not None:
        if len(labels) != len(positions):
            raise ValueError('路径内监督数量不符')
        result['labels'] = labels
    return result


def collate(features, pad_id, device):
    inputs, labels = base_collate(features, pad_id, device)
    b, q = inputs['positions'].shape
    count = max([1] + [len(pairs) for row in features for pairs in row['obstacle_offsets']])
    offsets = torch.zeros((b, q, count, 2), dtype=torch.float32, device=device)
    mask = torch.zeros((b, q, count), dtype=torch.bool, device=device)
    for i, row in enumerate(features):
        if len(row['obstacle_offsets']) != len(row['positions']):
            raise ValueError('集合与逐步标记未对齐')
        for j, pairs in enumerate(row['obstacle_offsets']):
            if pairs:
                offsets[i, j, :len(pairs)] = torch.tensor(pairs, dtype=torch.float32, device=device)
                mask[i, j, :len(pairs)] = True
    return {**inputs, 'obstacle_offsets': offsets, 'obstacle_mask': mask}, labels


class OffsetSetHead(nn.Module):
    def __init__(self, width, dropout, attention_width=64, offset_scale=10.):
        super().__init__()
        self.scale = offset_scale
        self.pair = nn.Sequential(nn.Linear(2, attention_width), nn.ReLU(),
                                  nn.Linear(attention_width, attention_width), nn.ReLU())
        self.query = nn.Linear(width, attention_width)
        self.project = nn.Linear(attention_width, width)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(width, len(TAGS))
        nn.init.normal_(self.output.weight, std=.02)
        nn.init.zeros_(self.output.bias)

    def forward(self, hidden, offsets, mask):
        encoded = self.pair(offsets / self.scale)
        scores = (self.query(hidden).unsqueeze(-2)*encoded).sum(-1)/math.sqrt(encoded.shape[-1])
        # 空集合和END显式为零；padding不影响softmax或聚合结果。
        weights = scores.float().masked_fill(~mask, -1e9).softmax(-1) * mask
        context = (weights.unsqueeze(-1)*encoded.float()).sum(-2).to(hidden.dtype)
        return self.output(self.dropout(hidden + self.project(context)))


class SetStepVerifier(StepVerifier):
    def __init__(self, config):
        super().__init__(config)
        config.set_attention_width = getattr(config, 'set_attention_width', 64)
        config.set_offset_scale = getattr(config, 'set_offset_scale', 10.)
        self.classifier = OffsetSetHead(config.d_model, config.dropout_rate,
                                        config.set_attention_width, config.set_offset_scale)

    def forward(self, input_ids, attention_mask, positions, kinds, obstacle_offsets, obstacle_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        gathered = hidden.gather(1, positions.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        logits = self.classifier(gathered, obstacle_offsets, obstacle_mask)
        classes = torch.arange(len(TAGS), device=logits.device)
        allowed = torch.where(kinds.unsqueeze(-1) == 1, classes >= 4, classes < 4)
        return logits.masked_fill(~allowed, -1e4)
