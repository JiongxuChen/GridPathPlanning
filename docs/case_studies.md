# 生成、验证与迭代修复的真实案例

以下案例来自T5-base保存预测。执行器只用于离线说明，未改写模型反馈。

## 1. 自然碰撞经两轮修复成功

来源：[sample_090bae767355c1fd86ec392d](../results/improvement_repair_iterative_after_multitask_pathwise/t5_base/test_id/iterative3/cases.jsonl.gz#sample_090bae767355c1fd86ec392d)；分区`test_id`，路线`self_hard`。

零基坐标(行,列)，S起点、G目标、#障碍：

```text
  0 1 2 3 4 5
0 . . . . # .
1 . G . . . .
2 . . . . . #
3 . . . . . .
4 . . . . . S
5 # . . . . .
```

最短距离7；参考路径`up left up up left left left`。

模型反馈：`invalid | step=2 | reason=out_of_bounds`。

### 修复前

路径：`up right left up up left left left`；真实标签：`invalid | step=2 | reason=out_of_bounds`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (4, 5) | (3, 5) | (3, 5) | 合法 |
| 2 | right | (3, 5) | (3, 6) | (3, 5) | ErrorReason.OUT_OF_BOUNDS |

### 修复后

路径：`up left up up left left left`；真实标签：`valid`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (4, 5) | (3, 5) | (3, 5) | 合法 |
| 2 | left | (3, 5) | (3, 4) | (3, 4) | 合法 |
| 3 | up | (3, 4) | (2, 4) | (2, 4) | 合法 |
| 4 | up | (2, 4) | (1, 4) | (1, 4) | 合法 |
| 5 | left | (1, 4) | (1, 3) | (1, 3) | 合法 |
| 6 | left | (1, 3) | (1, 2) | (1, 2) | 合法 |
| 7 | left | (1, 2) | (1, 1) | (1, 1) | 合法 |

### 轮次记录

| 轮次 | 工作输入 | 使用反馈 | 候选数 | 该轮保留路径 |
| --- | --- | --- | --- | --- |
| 1 | `up right left up up left left left` | `invalid ／ step=2 ／ reason=out_of_bounds` | 3 | `up up up left left left left` |
| 2 | `up up up left left left left` | `invalid ／ step=2 ／ reason=obstacle_collision` | 3 | `up left up up left left left` |

构造事件：`[{"index": 1, "kind": "insert", "primitive_token_edits": 1, "tokens": ["right"]}]`。修复后首错变化不能单独证明只消除了某个独立事件。

首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。

## 2. 基线验证漏检使无效路径被保留

来源：[sample_0455075b8c0d4327af680a86](../results/baseline/t5_base/test_id/cases.jsonl.gz#sample_0455075b8c0d4327af680a86)；分区`test_id`，路线`self_prefix`。

零基坐标(行,列)，S起点、G目标、#障碍：

```text
  0 1 2 3 4 5
0 . . . . S .
1 . . . . . #
2 . . . . . .
3 . . . . . .
4 . G . . . .
5 . . . . . .
```

最短距离7；参考路径`down down down down left left left`。

模型反馈：`valid`。

### 修复前

路径：`up down down down left left left`；真实标签：`invalid | step=1 | reason=out_of_bounds`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (0, 4) | (-1, 4) | (0, 4) | ErrorReason.OUT_OF_BOUNDS |

### 修复后

路径：`up down down down left left left`；真实标签：`invalid | step=1 | reason=out_of_bounds`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (0, 4) | (-1, 4) | (0, 4) | ErrorReason.OUT_OF_BOUNDS |

构造事件：`[{"index": 0, "kind": "substitute", "primitive_token_edits": 1, "tokens": ["up"]}]`。修复后首错变化不能单独证明只消除了某个独立事件。

首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。

## 3. 基线首错位置误报

来源：[sample_7f5ecc92704b0e7e8b92265c](../results/baseline/t5_base/test_id/cases.jsonl.gz#sample_7f5ecc92704b0e7e8b92265c)；分区`test_id`，路线`self_prefix`。

零基坐标(行,列)，S起点、G目标、#障碍：

```text
  0 1 2 3 4 5
0 . # . . . .
1 . . G # . .
2 . . . . . .
3 S # . . . .
4 . . . . . .
5 . . . . # .
```

最短距离4；参考路径`up up right right`。

模型反馈：`invalid | step=2 | reason=invalid_action_token`。

### 修复前

路径：`up up jump right right`；真实标签：`invalid | step=3 | reason=invalid_action_token`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (3, 0) | (2, 0) | (2, 0) | 合法 |
| 2 | up | (2, 0) | (1, 0) | (1, 0) | 合法 |
| 3 | jump | (1, 0) | None | (1, 0) | ErrorReason.INVALID_ACTION_TOKEN |

### 修复后

路径：`up up right right`；真实标签：`valid`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (3, 0) | (2, 0) | (2, 0) | 合法 |
| 2 | up | (2, 0) | (1, 0) | (1, 0) | 合法 |
| 3 | right | (1, 0) | (1, 1) | (1, 1) | 合法 |
| 4 | right | (1, 1) | (1, 2) | (1, 2) | 合法 |

构造事件：`[{"index": 2, "kind": "insert_invalid_token", "primitive_token_edits": 1, "tokens": ["jump"]}]`。修复后首错变化不能单独证明只消除了某个独立事件。

首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。

## 4. 验证误报时保留原有效路径

来源：[sample_363a08037a6215caa74fe529](../results/improvement_repair_iterative_after_multitask_pathwise/t5_base/test_id/iterative3/cases.jsonl.gz#sample_363a08037a6215caa74fe529)；分区`test_id`，路线`self_hard`。

零基坐标(行,列)，S起点、G目标、#障碍：

```text
  0 1 2 3 4 5
0 . . . . . G
1 . . . . . .
2 . . . # . .
3 . . . . . .
4 . S . . . .
5 . . . . . .
```

最短距离8；参考路径`up up up up right right right right`。

模型反馈：`invalid | step=9 | reason=goal_not_reached`。

### 修复前

路径：`up up up up right right right right`；真实标签：`valid`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (4, 1) | (3, 1) | (3, 1) | 合法 |
| 2 | up | (3, 1) | (2, 1) | (2, 1) | 合法 |
| 3 | up | (2, 1) | (1, 1) | (1, 1) | 合法 |
| 4 | up | (1, 1) | (0, 1) | (0, 1) | 合法 |
| 5 | right | (0, 1) | (0, 2) | (0, 2) | 合法 |
| 6 | right | (0, 2) | (0, 3) | (0, 3) | 合法 |
| 7 | right | (0, 3) | (0, 4) | (0, 4) | 合法 |
| 8 | right | (0, 4) | (0, 5) | (0, 5) | 合法 |

### 修复后

路径：`up up up up right right right right`；真实标签：`valid`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (4, 1) | (3, 1) | (3, 1) | 合法 |
| 2 | up | (3, 1) | (2, 1) | (2, 1) | 合法 |
| 3 | up | (2, 1) | (1, 1) | (1, 1) | 合法 |
| 4 | up | (1, 1) | (0, 1) | (0, 1) | 合法 |
| 5 | right | (0, 1) | (0, 2) | (0, 2) | 合法 |
| 6 | right | (0, 2) | (0, 3) | (0, 3) | 合法 |
| 7 | right | (0, 3) | (0, 4) | (0, 4) | 合法 |
| 8 | right | (0, 4) | (0, 5) | (0, 5) | 合法 |

### 轮次记录

| 轮次 | 工作输入 | 使用反馈 | 候选数 | 该轮保留路径 |
| --- | --- | --- | --- | --- |
| 1 | `up up up up right right right right` | `invalid ／ step=9 ／ reason=goal_not_reached` | 1 | `up up up up right right right right` |

首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。

## 5. 双错路径修复后仍失败

来源：[sample_153e150ebf07cf205db04b6c](../results/improvement_repair_iterative_after_multitask_pathwise/t5_base/test_ood/iterative3/cases.jsonl.gz#sample_153e150ebf07cf205db04b6c)；分区`test_ood`，路线`self_hard`。

零基坐标(行,列)，S起点、G目标、#障碍：

```text
  0 1 2 3 4 5
0 . . . . . .
1 G # . . . .
2 . . # . S .
3 # . . . . .
4 . . . . . .
5 . . . # . .
```

最短距离7；参考路径`up up left left left left down`。

模型反馈：`invalid | step=4 | reason=obstacle_collision`。

### 修复前

路径：`up left left left left left down left`；真实标签：`invalid | step=4 | reason=obstacle_collision`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (2, 4) | (1, 4) | (1, 4) | 合法 |
| 2 | left | (1, 4) | (1, 3) | (1, 3) | 合法 |
| 3 | left | (1, 3) | (1, 2) | (1, 2) | 合法 |
| 4 | left | (1, 2) | (1, 1) | (1, 2) | ErrorReason.OBSTACLE_COLLISION |

### 修复后

路径：`up left left left left`；真实标签：`invalid | step=4 | reason=obstacle_collision`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | up | (2, 4) | (1, 4) | (1, 4) | 合法 |
| 2 | left | (1, 4) | (1, 3) | (1, 3) | 合法 |
| 3 | left | (1, 3) | (1, 2) | (1, 2) | 合法 |
| 4 | left | (1, 2) | (1, 1) | (1, 2) | ErrorReason.OBSTACLE_COLLISION |

### 轮次记录

| 轮次 | 工作输入 | 使用反馈 | 候选数 | 该轮保留路径 |
| --- | --- | --- | --- | --- |
| 1 | `up left left left left left down left` | `invalid ／ step=4 ／ reason=obstacle_collision` | 3 | `up left left down left left` |
| 2 | `up left left down left left` | `invalid ／ step=4 ／ reason=obstacle_collision` | 3 | `up left left left left` |

构造事件：`[{"index": 7, "kind": "insert", "primitive_token_edits": 1, "tokens": ["left"]}, {"index": 1, "kind": "substitute", "primitive_token_edits": 1, "tokens": ["left"]}]`。修复后首错变化不能单独证明只消除了某个独立事件。

首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。

## 6. 修复成功但仍有多余动作

来源：[sample_253d127dc00cfe8696167603](../results/improvement_repair_iterative_after_multitask_pathwise/t5_base/test_id/iterative3/cases.jsonl.gz#sample_253d127dc00cfe8696167603)；分区`test_id`，路线`self_hard`。

零基坐标(行,列)，S起点、G目标、#障碍：

```text
  0 1 2 3 4 5
0 # . . . . .
1 . . . . . .
2 . . . . # .
3 # . . . . .
4 S . G . . .
5 . . . . . .
```

最短距离2；参考路径`right right`。

模型反馈：`invalid | step=3 | reason=goal_not_reached`。

### 修复前

路径：`right down`；真实标签：`invalid | step=3 | reason=goal_not_reached`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | right | (4, 0) | (4, 1) | (4, 1) | 合法 |
| 2 | down | (4, 1) | (5, 1) | (5, 1) | 合法 |
| 3 | END | (5, 1) | None | (5, 1) | ErrorReason.GOAL_NOT_REACHED |

### 修复后

路径：`right down right up`；真实标签：`valid`。

| 步骤 | 动作 | 执行前 | 尝试位置 | 执行后 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 1 | right | (4, 0) | (4, 1) | (4, 1) | 合法 |
| 2 | down | (4, 1) | (5, 1) | (5, 1) | 合法 |
| 3 | right | (5, 1) | (5, 2) | (5, 2) | 合法 |
| 4 | up | (5, 2) | (4, 2) | (4, 2) | 合法 |

### 轮次记录

| 轮次 | 工作输入 | 使用反馈 | 候选数 | 该轮保留路径 |
| --- | --- | --- | --- | --- |
| 1 | `right down` | `invalid ／ step=3 ／ reason=goal_not_reached` | 3 | `right down right up` |

构造事件：`[{"index": 1, "kind": "substitute", "primitive_token_edits": 1, "tokens": ["down"]}]`。修复后首错变化不能单独证明只消除了某个独立事件。

首次失败之后的后缀没有被实际执行；有效路径也可能不是最短路径。

