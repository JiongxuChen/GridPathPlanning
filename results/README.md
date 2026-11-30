# 当前公开结果

| 目录 | 当前研究 |
| --- | --- |
| v3/ | 四模型G60＋C140朴素基线 |
| improvement_verify_5level_v3/ | 五配置比较汇总 |
| improvement_verify_*_v3/ | 各验证配置的原始标准报告 |
| improvements/improvement_verify_multitask_v3/ | 多任务路线与消融的统一索引、CSV和JSON |
| improvement_repair_first_action_v3/ | 单候选首步禁向对照 |
| improvement_repair_candidaterank_after_multitask_v3/ | multitask后grammar／hard候选排序 |
| improvement_repair_candidaterank_after_relationset_v3/ | relation_set后相同候选协议 |

各方法按模型／dev、test_id、test_ood保存报告。metrics、verification、by_error、candidate_verification、pool_diagnostics分别描述最终路径、原验证、错误分组、新候选验证及池覆盖；不同方法按实际协议导出适用文件。

逐例以cases.jsonl.gz与verification_cases.jsonl.gz无损保存。完整说明和CPU核验命令见[复现指南](../docs/reproduce.md)，跨方法指标见[结果总览](../docs/results_overview.md)。archive只保存历史证据；当前主表和默认复核不读取归档面板。相对链接保留原证据身份的导航，不存储第二份结果。
