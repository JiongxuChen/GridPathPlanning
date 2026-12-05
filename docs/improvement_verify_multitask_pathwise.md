# 路径级多任务验证：tracker与开发校准

## 1. 目标与范围

基于同一冻结基线，以T5-base改进碰撞／越界首错诊断、有效路径保护及G60自然生成诊断。独立训练两份V：有tracker和无tracker；每份再用有／无开发校准解码，构成完整2×2。保留其他三个模型的运行接口。这里只评价原C140与G60，不将修复新候选混入训练、开发校准或验证主指标。

## 2. 输入、网络与损失

输入只含原网格、编号动作与END。tracker静态复制起点、目标、障碍和动作ID；不输入计算好的中间坐标、相对障碍偏移或规则事实。五种动作的二维位移嵌入从零学习，逐步递推内部状态；神经边界／障碍／目标头结合T5文本残差预测六类logits。

六类为continue、碰撞、越界、非法词、valid_end、未到目标。动作位置只比较前四类，END只比较最后两类；输出是首个模型预测错误或valid。没有执行器回填。

每记录只监督合法前缀和首错决定位置，首错后／padding屏蔽。诊断损失为0.5×(前缀平均CE＋决定位置CE)＋0.25×最危险合法位置的softplus误报margin；首步错误的空前缀为0，不隐含双倍权重。有效END也参与最危险合法位置惩罚。另加0.5坐标辅助损失和0.25×(障碍＋边界)辅助损失。辅助真值只用于训练或离线评分，不进入预测。

无tracker分支用独立神经坐标／诊断头，保留同一pathwise诊断目标和坐标监督，移除递推与空间分支。此消融比较整体状态建模配方，不只隔离单个加法。

## 3. 训练、校准与消融

G固定不重训，V只用原1000记录三遍，seed42、750更新、3000暴露，固定末遍latest。校准只接收开发G60＋C140的200条记录分数，为四种错误各拟合一个全局偏置；无校准直接复现原始softmax。每网络单独冻结偏置、来源与五折开发留出诊断，不用测试标签拟合或选参。

main=有tracker＋校准；no_tracker=无tracker＋校准；no_calibration=有tracker＋零偏置；no_tracker_no_calibration=两者都无。四组完整报告，不按测试选择胜者。

## 4. 执行顺序

先完成阶段四所选模型的开发与测试，再依次运行：

```bash
bash scripts/run_improvement_verify_multitask_pathwise.sh prepare --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh train --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh source-dev --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh calibrate --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh evaluate --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh test --models t5_base
```

--variants可指定四组选项子集，--models可指定多个模型；开发与测试保持同一集合。正式训练／推理支持--device cuda:0 --min-free-gib 4，均交用户执行。现有网络已完整训练，不追加更新。来源变化拒绝复用；只读CPU核验用review --split dev／test_id／test_ood。

## 5. 评价结果

C140分类分母140、诊断分母80；G60联合只以真实无效数为分母。结果目录results/improvement_verify_multitask_pathwise，完整CSV和逐例概率分别保留。

| 分区 | 选项 | C分类 | C F1 | C定位 | C联合 | G分类 | G联合 | G有效误报 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 开发 | main | 139/140 | 0.9927 | 80/80 | 80/80 | 60/60 | 18/18 | 0 |
| 开发 | no_tracker | 84/140 | 0.4943 | 43/80 | 37/80 | 36/60 | 3/18 | 19 |
| 开发 | no_calibration | 89/140 | 0.6169 | 28/80 | 28/80 | 43/60 | 0/18 | 0 |
| 开发 | no_tracker_no_calibration | 90/140 | 0.6280 | 30/80 | 29/80 | 40/60 | 0/18 | 3 |
| 单错测试 | main | 135/140 | 0.9635 | 76/80 | 76/80 | 59/60 | 13/13 | 1 |
| 单错测试 | no_tracker | 87/140 | 0.5327 | 41/80 | 34/80 | 35/60 | 1/13 | 25 |
| 单错测试 | no_calibration | 87/140 | 0.5992 | 26/80 | 26/80 | 48/60 | 0/13 | 0 |
| 单错测试 | no_tracker_no_calibration | 89/140 | 0.6194 | 27/80 | 25/80 | 44/60 | 0/13 | 4 |
| 双错测试 | main | 137/140 | 0.9780 | 80/80 | 80/80 | 59/60 | 13/13 | 1 |
| 双错测试 | no_tracker | 92/140 | 0.5592 | 37/80 | 30/80 | 35/60 | 1/13 | 25 |
| 双错测试 | no_calibration | 114/140 | 0.8139 | 31/80 | 31/80 | 48/60 | 0/13 | 0 |
| 双错测试 | no_tracker_no_calibration | 98/140 | 0.6938 | 24/80 | 21/80 | 44/60 | 0/13 | 4 |

### 完整方法按错误类型

| 分区 | 类型 | 无效数 | 定位正确 | 类型正确 | 联合正确 |
| --- | --- | --- | --- | --- | --- |
| 开发 | obstacle_collision | 20 | 20 | 20 | 20 |
| 开发 | out_of_bounds | 20 | 20 | 20 | 20 |
| 开发 | invalid_action_token | 20 | 20 | 20 | 20 |
| 开发 | goal_not_reached | 20 | 20 | 20 | 20 |
| 单错测试 | obstacle_collision | 20 | 20 | 20 | 20 |
| 单错测试 | out_of_bounds | 20 | 19 | 20 | 19 |
| 单错测试 | invalid_action_token | 20 | 20 | 20 | 20 |
| 单错测试 | goal_not_reached | 20 | 17 | 17 | 17 |
| 双错测试 | obstacle_collision | 20 | 20 | 20 | 20 |
| 双错测试 | out_of_bounds | 20 | 20 | 20 | 20 |
| 双错测试 | invalid_action_token | 20 | 20 | 20 | 20 |
| 双错测试 | goal_not_reached | 20 | 20 | 20 | 20 |


完整方法单错／双错C140 F1为0.9635／0.9780，G测试分类59/60、联合13/13，仍有1条有效误报。去校准后有tracker的G联合为0/13；无tracker＋校准检出能力不等于空间联合诊断能力，四组和反向结果均需保留。

## 6. 资源与产物

两份网络训练及原始分数会话合计210.412秒，约0.058448 GPU小时；共享账本保留全部已发生计算。raw/balanced、raw/no_tracker保存同方法源概率，calibration保存公开拟合证据，模型／分区／选项下保存cases、binding和summary。源码、数据、权重及开发来源均绑定。

## 7. 局限

每类20条、G自然无效13条与单seed限制估计精度。固定测试集已查看，不宣称新盲测。dev原拟合成绩与五折留出成绩分开，偏置只能调整分数平衡，不能替代缺失的状态推理。

双错测试仅要求预测首次失败，不要求同时列出两个错误；首错之后的后缀并未执行。当前双错的非法词可见性和首错位置分布有变化，因此较高的双错Macro-F1／联合诊断不证明其难度更高，亦不证明完整多错修复成功。分母与构造边界见[数据说明](phase3.md)，与基线及修复的对应关系见[全流程结果](pipeline_results.md)。

## 8. 修复接入

冻结main验证器后，由[迭代修复](improvement_repair_iterative_after_multitask_pathwise.md)评价新候选，G仍固定。验证主指标和修复候选复核分别计数。
