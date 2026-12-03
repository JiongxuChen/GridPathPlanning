# 当前公开结果

| 目录 | 当前研究 |
| --- | --- |
| v3/ | 四模型G60＋C140朴素基线 |
| improvement_verify_5level_v3/ | 五配置比较汇总 |
| improvement_verify_*_v3/ | 各验证配置的原始标准报告 |
| improvement_verify_multitask_no_tracker_v3/ | 无tracker、未校准源网络的逐例证据 |
| improvement_verify_multitask_no_tracker_calibrated_v3/ | 同一无tracker源网络的开发校准结果 |
| improvement_verify_multitask_tracker_v3/、…calibrated_v3/ | tracker源网络与完整校准主线的逐例证据 |
| improvement_verify_multitask_v3/ | 多任务路线与消融的统一索引、CSV和JSON |
| improvement_verify_multitask_pathwise_v3/ | pathwise四组完整验证、留出诊断及校准公开证据 |
| improvement_verify_multitask_pathwise_v3/raw/balanced/ | 同方法tracker未校准概率，作为源证据 |
| improvement_repair_iterative_after_multitask_pathwise_v3/ | 单轮三／六候选及两轮三候选，含逐轮、覆盖与成本 |
| improvement_repair_first_action_v3/ | 单候选首步禁向对照 |
| improvement_repair_candidaterank_after_multitask_v3/ | multitask后grammar／hard候选排序 |
| improvement_repair_candidaterank_after_relationset_v3/ | relation_set后相同候选协议 |

各方法按模型／dev、test_id、test_ood保存报告。metrics、verification、by_error、candidate_verification、pool_diagnostics分别描述最终路径、原验证、错误分组、新候选验证及池覆盖；不同方法按实际协议导出适用文件。

逐例以cases.jsonl.gz与verification_cases.jsonl.gz无损保存。完整说明和CPU核验命令见[复现指南](../docs/reproduce.md)，跨方法指标见[结果总览](../docs/results_overview.md)。本目录只保留v3基线与改进，方法目录直接置于results下，不使用额外聚合层或无版本链接别名。

新的pathwise逐例证据包含2400条最终验证、1200条两网络原始分数、1260条有限轮修复案例。对应G60与C140是同一批输入在不同配置下的视图，不能按4860个独立样本解释。公开校准证据位于统一pathwise结果目录的`calibration/`，不自动带入独立复现。
