# 路径级验证引导的有限轮候选修复

## 1. 目标与范围

冻结baseline生成器和pathwise完整验证器，不新增训练。在同一G60＋C140上比较单轮三候选single3、单轮六候选single6、两轮各三候选iterative3。受控修复仅取C140无效80，四类各20；每种预算均报告模型／执行器反馈×grammar／hard。

## 2. 候选生成与选择

grammar只允许四方向动作、合法分隔和EOS；hard在同一语法上禁止重复所称首错方向，且只作用于新后缀第一步。约束不访问障碍或真实首错，不暗中使用BFS。每轮一次确定性beam生成，不补采样，三配置最大池预算分别3／6／6。

G60固定model_keep：只有候选被神经V判valid且瓶颈分数严格超过原路径，才替换最终保留路径，平分保留原路径。invalid80固定model选候选，不搜索选择参数。所有新候选用同一冻结V和开发偏置复核。成功覆盖、oracle漏选与错误转移只在路线决定后离线评分。

iterative3分别维护工作路径和最终保留路径。第二轮可继续修复尚被判无效的新工作路径；保留路径不因探索变差而被强制覆盖。新工作路径重做神经验证；执行器反馈只在显式executor分支给出。模型判有效、格式失败、重复路径、预算耗尽等停止原因分别记录。

## 3. 指标与消融

G60报直接／最终成功、可行、最优、修好原失败、破坏原有效、净增和长度；invalid80报修复率、可行、最优、每类错误和残余转移。另报新候选验证、池覆盖／重复／漏选、每轮增损、工作路径变化、神经／空后缀贡献、实际G/V前向、缓存和耗时。

single3与single6检验单轮候选数；single6与iterative3具有同一最大六候选预算，检验重新诊断和分轮探索；grammar与hard检验首步约束。最大预算相同不保证实际前向或生成长度相同，需一并报告。

### 主线配置选择

最终报告采用模型反馈＋iterative3＋hard。只比较开发集的六个预算×策略配置：优先G60成功，其次C80修复和G最优成功，平分偏好较少最大候选及较少轮次。开发两轮hard为G55/60、C75/80、最优52/60，其他配置G最高50/60；因此G目标已唯一确定配置。模型反馈是主研究路线，执行器只作为同配置对照，不参与选择。

完整开发排名、依据和全流程表见[结果对照](pipeline_results.md)及results/comparison/selection.json。该说明是对已有开发结果的可核查解释，不作为事前预注册证明。所有测试配置完整保留；尤其双错C80两轮hard的69/80低于单轮六候选70/80，不能据测试逐项换成赢家。

## 4. 执行顺序

基线及pathwise验证的同模型输出完整后运行：

```bash
bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh prepare --models t5_base
bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh evaluate --models t5_base
bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh test --models t5_base
```

默认三配置；--variants single3 single6 iterative3可固定子集，--models支持其他已准备模型，--device和--min-free-gib控制正式GPU会话。无需训练。中断重复同命令按绑定续跑；CPU复核用review --split dev／test_id／test_ood。正式推理由用户启动。

## 5. 完整结果

### G60端到端

| 分区 | 预算 | 反馈 | 策略 | 成功 | 可行 | 最优成功 | 修好原失败 | 破坏原有效 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 开发 | single3 | self | grammar | 47/60 | 78.33% | 47/60 | 5/18 | 0 |
| 开发 | single3 | self | hard | 49/60 | 81.67% | 49/60 | 7/18 | 0 |
| 开发 | single3 | executor | grammar | 47/60 | 78.33% | 47/60 | 5/18 | 0 |
| 开发 | single3 | executor | hard | 49/60 | 81.67% | 49/60 | 7/18 | 0 |
| 开发 | single6 | self | grammar | 49/60 | 81.67% | 49/60 | 7/18 | 0 |
| 开发 | single6 | self | hard | 50/60 | 83.33% | 49/60 | 8/18 | 0 |
| 开发 | single6 | executor | grammar | 49/60 | 81.67% | 49/60 | 7/18 | 0 |
| 开发 | single6 | executor | hard | 50/60 | 83.33% | 49/60 | 8/18 | 0 |
| 开发 | iterative3 | self | grammar | 49/60 | 81.67% | 48/60 | 7/18 | 0 |
| 开发 | iterative3 | self | hard | 55/60 | 91.67% | 52/60 | 13/18 | 0 |
| 开发 | iterative3 | executor | grammar | 49/60 | 81.67% | 48/60 | 7/18 | 0 |
| 开发 | iterative3 | executor | hard | 55/60 | 91.67% | 52/60 | 13/18 | 0 |
| 单错测试 | single3 | self | grammar | 50/60 | 85.00% | 49/60 | 3/13 | 0 |
| 单错测试 | single3 | self | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 单错测试 | single3 | executor | grammar | 50/60 | 85.00% | 49/60 | 3/13 | 0 |
| 单错测试 | single3 | executor | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 单错测试 | single6 | self | grammar | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 单错测试 | single6 | self | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 单错测试 | single6 | executor | grammar | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 单错测试 | single6 | executor | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 单错测试 | iterative3 | self | grammar | 52/60 | 88.33% | 50/60 | 5/13 | 0 |
| 单错测试 | iterative3 | self | hard | 55/60 | 93.33% | 53/60 | 8/13 | 0 |
| 单错测试 | iterative3 | executor | grammar | 52/60 | 88.33% | 50/60 | 5/13 | 0 |
| 单错测试 | iterative3 | executor | hard | 55/60 | 93.33% | 53/60 | 8/13 | 0 |
| 双错测试 | single3 | self | grammar | 50/60 | 85.00% | 49/60 | 3/13 | 0 |
| 双错测试 | single3 | self | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 双错测试 | single3 | executor | grammar | 50/60 | 85.00% | 49/60 | 3/13 | 0 |
| 双错测试 | single3 | executor | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 双错测试 | single6 | self | grammar | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 双错测试 | single6 | self | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 双错测试 | single6 | executor | grammar | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 双错测试 | single6 | executor | hard | 51/60 | 86.67% | 50/60 | 4/13 | 0 |
| 双错测试 | iterative3 | self | grammar | 52/60 | 88.33% | 50/60 | 5/13 | 0 |
| 双错测试 | iterative3 | self | hard | 55/60 | 93.33% | 53/60 | 8/13 | 0 |
| 双错测试 | iterative3 | executor | grammar | 52/60 | 88.33% | 50/60 | 5/13 | 0 |
| 双错测试 | iterative3 | executor | hard | 55/60 | 93.33% | 53/60 | 8/13 | 0 |

### C140共享无效80

| 分区 | 预算 | 反馈 | 策略 | 修复成功 | 可行 | 最优成功 |
| --- | --- | --- | --- | --- | --- | --- |
| 开发 | single3 | self | grammar | 62/80 | 86.25% | 51/80 |
| 开发 | single3 | self | hard | 66/80 | 90.00% | 55/80 |
| 开发 | single3 | executor | grammar | 62/80 | 86.25% | 51/80 |
| 开发 | single3 | executor | hard | 66/80 | 90.00% | 55/80 |
| 开发 | single6 | self | grammar | 75/80 | 96.25% | 61/80 |
| 开发 | single6 | self | hard | 75/80 | 96.25% | 61/80 |
| 开发 | single6 | executor | grammar | 75/80 | 96.25% | 61/80 |
| 开发 | single6 | executor | hard | 75/80 | 96.25% | 61/80 |
| 开发 | iterative3 | self | grammar | 70/80 | 91.25% | 55/80 |
| 开发 | iterative3 | self | hard | 75/80 | 97.50% | 61/80 |
| 开发 | iterative3 | executor | grammar | 72/80 | 91.25% | 56/80 |
| 开发 | iterative3 | executor | hard | 76/80 | 97.50% | 61/80 |
| 单错测试 | single3 | self | grammar | 63/80 | 86.25% | 46/80 |
| 单错测试 | single3 | self | hard | 65/80 | 90.00% | 46/80 |
| 单错测试 | single3 | executor | grammar | 66/80 | 86.25% | 47/80 |
| 单错测试 | single3 | executor | hard | 69/80 | 91.25% | 47/80 |
| 单错测试 | single6 | self | grammar | 69/80 | 93.75% | 48/80 |
| 单错测试 | single6 | self | hard | 70/80 | 93.75% | 49/80 |
| 单错测试 | single6 | executor | grammar | 73/80 | 93.75% | 49/80 |
| 单错测试 | single6 | executor | hard | 74/80 | 95.00% | 50/80 |
| 单错测试 | iterative3 | self | grammar | 67/80 | 90.00% | 48/80 |
| 单错测试 | iterative3 | self | hard | 71/80 | 95.00% | 50/80 |
| 单错测试 | iterative3 | executor | grammar | 71/80 | 90.00% | 49/80 |
| 单错测试 | iterative3 | executor | hard | 76/80 | 96.25% | 51/80 |
| 双错测试 | single3 | self | grammar | 62/80 | 85.00% | 37/80 |
| 双错测试 | single3 | self | hard | 65/80 | 88.75% | 38/80 |
| 双错测试 | single3 | executor | grammar | 62/80 | 85.00% | 37/80 |
| 双错测试 | single3 | executor | hard | 65/80 | 88.75% | 38/80 |
| 双错测试 | single6 | self | grammar | 69/80 | 92.50% | 41/80 |
| 双错测试 | single6 | self | hard | 70/80 | 93.75% | 42/80 |
| 双错测试 | single6 | executor | grammar | 69/80 | 92.50% | 41/80 |
| 双错测试 | single6 | executor | hard | 70/80 | 93.75% | 42/80 |
| 双错测试 | iterative3 | self | grammar | 65/80 | 87.50% | 38/80 |
| 双错测试 | iterative3 | self | hard | 69/80 | 93.75% | 42/80 |
| 双错测试 | iterative3 | executor | grammar | 66/80 | 87.50% | 39/80 |
| 双错测试 | iterative3 | executor | hard | 71/80 | 95.00% | 43/80 |


共享测试G直接47/60，两轮hard最终55/60、最优53/60，修好8/13原失败且原成功零破坏；单轮三／六候选均51/60。受控无效80模型反馈两轮hard单错71/80、双错69/80，单轮六候选70/80、70/80，迭代不是所有面板都更好。

每类细分、新候选验证和每轮成本在方法目录的by_error、candidate_verification、pool_diagnostics、rounds、costs等CSV中完整保存，不以总体成功率代替它们。

## 6. 成本与来源

九个正式会话共0.060262 GPU小时，无新增训练。三配置逐例、来源、summary与CPU review保留在results/improvement_repair_iterative_after_multitask_pathwise。单轮三候选可以正式运行测成本，或从同方法两轮真实第一轮精确导入；导入零新增推理不代表该策略自身成本为零。

## 7. 局限

模型误判有效会提前停止；候选池覆盖不足和成功候选误拒是不同瓶颈。成功但绕路不等于最优。受控与自然错误分布不同，测试G跨单／双错共享，不重复计算为120题。结果是固定面板配对评价。单／双错只改变受控C的无效候选，共享G不构成两个独立实验；首错诊断正确不保证第二个错误已消除。含后缀非法词、首错暴露位置及原始事件变化需结合[数据说明](phase3.md)解释。

## 8. 案例

[主线真实案例](case_studies.md)列出修复前后逐步坐标、模型及真实反馈和轮次。真实轨迹在首次错误停止，未执行后缀不能当作实际状态。生成案例的CPU命令为python scripts/analyze_cases.py。
