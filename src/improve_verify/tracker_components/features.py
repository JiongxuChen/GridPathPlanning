"""静态输入抄录与离线辅助标签严格分离；预测不计算执行轨迹。"""
import torch
from baseline.planning.protocol import ACTION_MARKER, END_MARKER, actions_of
from baseline.planning.model import collate as text_collate
from baseline.common.format_prompt import render
from improve_verify.coordinate_heads.targets import coordinate_targets

ACTIONS = ('up', 'down', 'left', 'right', '<unknown>')


def feature(tokenizer, grid, candidate, limit, labels=None):
    if (grid.rows, grid.cols) != (6, 6): raise ValueError('当前递推模型固定6×6')
    actions = actions_of(candidate)
    text = render(grid, actions, 'format')
    ids = tokenizer(text, truncation=False)['input_ids']
    if len(ids) > limit: raise ValueError('验证输入超长，拒绝截断')
    marker, end = (tokenizer.convert_tokens_to_ids(t) for t in (ACTION_MARKER, END_MARKER))
    positions = [i for i, t in enumerate(ids) if t in (marker, end)]
    if len(positions) != len(actions)+1 or ids[positions[-1]] != end:
        raise ValueError('动作/END标记不匹配')
    # 仅复制用户给定字段；没有路径累加、障碍相对位置或规则判定。
    result = {'input_ids': ids, 'positions': positions, 'kinds': [0]*len(actions)+[1],
              'action_ids': [ACTIONS.index(a) if a in ACTIONS[:4] else 4 for a in actions]+[4],
              'start': list(grid.start), 'goal': list(grid.goal),
              'obstacles': [list(p) for p in sorted(grid.obstacles)]}
    if labels is not None:
        result['labels'] = list(labels)
        result.update(coordinate_targets(grid, actions, labels))
        # 以下只在训练或离线审计调用，永远不传入model.forward。
        spatial, boundary, sides = [], [], []
        for r, c in zip(result['row_labels'], result['col_labels'], strict=True):
            if r == -100:
                spatial.append([-100]*len(result['obstacles'])); boundary.append(-100); sides.append([-100]*4)
            else:
                point = (r-1, c-1)
                spatial.append([int(point == tuple(p)) for p in result['obstacles']])
                boundary.append(int(not (0 <= point[0] < 6 and 0 <= point[1] < 6)))
                sides.append([int(point[0]<0),int(point[0]>5),int(point[1]<0),int(point[1]>5)])
        result.update(obstacle_labels=spatial, boundary_labels=boundary,boundary_side_labels=sides)
    return result


def collate(features, pad_id, device):
    inputs, labels = text_collate(features, pad_id, device)
    batch, steps = inputs['positions'].shape
    obstacles = max(1, max(len(f['obstacles']) for f in features))
    inputs.update(action_ids=torch.full((batch,steps),4,dtype=torch.long,device=device),
                  start=torch.tensor([f['start'] for f in features],dtype=torch.float32,device=device)/5,
                  goal=torch.tensor([f['goal'] for f in features],dtype=torch.float32,device=device)/5,
                  obstacles=torch.zeros(batch,obstacles,2,device=device),
                  obstacle_mask=torch.zeros(batch,obstacles,dtype=torch.bool,device=device))
    targets = {k:torch.full_like(labels,-100) for k in ('row_labels','col_labels','boundary_labels')}
    targets['boundary_side_labels'] = torch.full((batch,steps,4),-100,dtype=torch.long,device=device)
    targets['obstacle_labels'] = torch.full((batch,steps,obstacles),-100,dtype=torch.long,device=device)
    for i,f in enumerate(features):
        q, n = len(f['positions']),len(f['obstacles'])
        inputs['action_ids'][i,:q] = torch.tensor(f['action_ids'],device=device)
        if n:
            inputs['obstacles'][i,:n] = torch.tensor(f['obstacles'],device=device)/5
            inputs['obstacle_mask'][i,:n] = True
        if 'labels' in f:
            for key in ('row_labels','col_labels','boundary_labels'):
                targets[key][i,:q] = torch.tensor(f[key],device=device)
            targets['boundary_side_labels'][i,:q] = torch.tensor(f['boundary_side_labels'],device=device)
            if n: targets['obstacle_labels'][i,:q,:n] = torch.tensor(f['obstacle_labels'],device=device)
    return inputs, labels, targets
