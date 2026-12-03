"""仅由网格和候选构造四档输入；不读取真值或合法前缀。"""
from ..planning.protocol import ACTION_MARKER, END_MARKER, actions_of, virtual_states
from . import level_for

NEIGHBORS = (
    ("NW", -1, -1), ("N", -1, 0), ("NE", -1, 1),
    ("W", 0, -1), ("CENTER", 0, 0), ("E", 0, 1),
    ("SW", 1, -1), ("S", 1, 0), ("SE", 1, 1),
)


def occupancy(grid, proposed):
    parts = []
    for name, dr, dc in NEIGHBORS:
        coord = (proposed[0] + dr, proposed[1] + dc)
        value = ("outside" if not grid.in_bounds(coord) else
                 "blocked" if coord in grid.obstacles else "free")
        parts.append(f"{name} {value}")
    return "; ".join(parts)


def render(grid, candidate, level):
    _, number, _, _ = level_for(level)
    actions = actions_of(candidate)
    obstacles = "; ".join(f"row {r} col {c}" for r, c in sorted(grid.obstacles)) or "none"
    lines = [
        f"Verify all actions. Grid rows {grid.rows} cols {grid.cols}. "
        f"Start row {grid.start[0]} col {grid.start[1]}. "
        f"Goal row {grid.goal[0]} col {grid.goal[1]}. Obstacles: {obstacles}.",
        "Predict each action status and the final goal status. Check the entire candidate.",
    ]
    # 格式整理不计算轨迹；状态辅助起只累加位移，遇碰撞/越界不停止。
    states = virtual_states(grid.start, actions) if number >= 2 else None
    if states is not None:
        lines.append("Coordinates below are unchecked displacement sums, not legal execution.")
    for i, action in enumerate(actions):
        line = f"{ACTION_MARKER} step {i + 1} action {action}."
        if states is not None:
            before, after = states[i:i + 2]
            line += (f" From row {before[0]} col {before[1]} "
                     f"to row {after[0]} col {after[1]}.")
        if number >= 3:
            offsets = "; ".join(f"dr {r - after[0]} dc {c - after[1]}"
                                for r, c in sorted(grid.obstacles)) or "none"
            line += f" Obstacle minus proposed offsets: {offsets}."
        if number >= 4:
            # 保留等级3信息，仅追加规则事实，使四档成为嵌套信息对照。
            line += f" Local occupancy around proposed: {occupancy(grid, after)}."
        lines.append(line)
    end = f"{END_MARKER} END of candidate."
    if states is not None:
        end += f" Unchecked end row {states[-1][0]} col {states[-1][1]}."
    if number >= 3:
        end += (f" Goal minus end dr {grid.goal[0] - states[-1][0]} "
                f"dc {grid.goal[1] - states[-1][1]}.")
    lines.append(end)
    return "\n".join(lines)
