"""仅构造训练/离线评分标签；不得在模型预测时调用。"""
from baseline.common.types import ACTION_DELTAS
from baseline.planning.protocol import actions_of


def coordinate_targets(grid, candidate, trace_labels):
    """监督合法前缀及首错拟议位置；首错后和未知词位置全部屏蔽。"""
    if grid.rows != 6 or grid.cols != 6:
        raise ValueError("当前辅助头固定6×6，不能隐式裁剪其他尺寸")
    actions = actions_of(candidate)
    if len(trace_labels) != len(actions) + 1:
        raise ValueError("标签与动作数不符")
    ended = False
    for i, tag in enumerate(trace_labels):
        if ended:
            if tag != -100:
                raise ValueError("首错后不能继续监督")
        elif i < len(actions):
            if tag not in range(4):
                raise ValueError("动作标签不合法")
            ended = tag != 0
        elif tag not in (4, 5):
            raise ValueError("缺少END标签")
    row, col = grid.start
    rows, cols = [], []
    for i, action in enumerate(actions):
        delta = ACTION_DELTAS.get(action)
        if delta is not None:
            row += delta[0]
            col += delta[1]
        supervised = trace_labels[i] != -100 and delta is not None and trace_labels[i] != 3
        rows.append(row + 1 if supervised else -100)
        cols.append(col + 1 if supervised else -100)
    supervised = trace_labels[-1] in (4, 5)
    rows.append(row + 1 if supervised else -100)
    cols.append(col + 1 if supervised else -100)
    if any(x != -100 and x not in range(8) for x in rows + cols):
        raise ValueError("受监督位置超出[-1,6]；不能裁剪或监督首错后轨迹")
    return {"row_labels": rows, "col_labels": cols}


def coordinate_metrics(rows, cases):
    """只读取已保存的神经坐标，真值由离线记录构造。"""
    from baseline.common.data_schema import grid_from_record
    by_id = {c["sample_id"]: c for c in cases}
    total = row_ok = col_ok = pair_ok = decisive_n = decisive_ok = missing = 0
    for row in rows:
        targets = coordinate_targets(grid_from_record(row), row["candidate_plan"], row["trace_labels"])
        supervised = [i for i, r in enumerate(targets["row_labels"]) if r != -100]
        decisions = [i for i, tag in enumerate(row["trace_labels"]) if tag != -100]
        last = decisions[-1]
        total += len(supervised)
        decisive_n += last in supervised
        detail = by_id[row["sample_id"]]["self_verification"]["detail"]
        predicted = detail.get("coordinate_predictions")
        if predicted is None:
            missing += 1
            continue
        if len(predicted) != len(targets["row_labels"]):
            raise ValueError("保存的坐标预测长度不符")
        for i, (r, c) in enumerate(zip(targets["row_labels"], targets["col_labels"], strict=True)):
            if r == -100:
                continue
            ro, co = predicted[i][0] == r - 1, predicted[i][1] == c - 1
            row_ok += ro
            col_ok += co
            pair_ok += ro and co
        # 非法动作决定位置没有坐标监督，不能把它之前的合法位置当作首错坐标。
        if last in supervised:
            decisive_ok += predicted[last] == [targets["row_labels"][last] - 1, targets["col_labels"][last] - 1]
    return {"count": len(rows), "missing_coordinate_prediction_count": missing,
            "supervised_positions": total, "row_correct": row_ok, "col_correct": col_ok,
            "pair_correct": pair_ok, "row_accuracy": row_ok / total if total else None,
            "col_accuracy": col_ok / total if total else None, "pair_accuracy": pair_ok / total if total else None,
            "decisive_positions": decisive_n, "decisive_pair_correct": decisive_ok,
            "decisive_pair_accuracy": decisive_ok / decisive_n if decisive_n else None,
            "truth_used_only_offline": True}
