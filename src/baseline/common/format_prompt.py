"""仅整理候选动作格式，不计算状态或规则事实。"""
from baseline.planning.protocol import ACTION_MARKER,END_MARKER,actions_of

def render(grid,candidate,level='format'):
    if level!='format':raise ValueError('主线仅使用格式整理输入')
    actions=actions_of(candidate)
    obstacles='; '.join(f'row {r} col {c}' for r,c in sorted(grid.obstacles)) or 'none'
    lines=[f'Verify all actions. Grid rows {grid.rows} cols {grid.cols}. Start row {grid.start[0]} col {grid.start[1]}. Goal row {grid.goal[0]} col {grid.goal[1]}. Obstacles: {obstacles}.','Predict each action status and the final goal status. Check the entire candidate.']
    lines += [f'{ACTION_MARKER} step {i+1} action {a}.' for i,a in enumerate(actions)]
    lines.append(f'{END_MARKER} END of candidate.')
    return '\n'.join(lines)
