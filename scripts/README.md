# 运行入口与辅助脚本

根目录只保留日常入口：

| 文件 | 用途 |
| --- | --- |
| run_baseline_v3.sh | 资源、准备、训练、开发、两测试及CPU复核 |
| run_verify_5level_v3.sh | 状态提示验证路线，五配置比较 |
| run_multitask_improvement_v3.sh | 多任务验证路线，默认2×2消融 |
| run_pathwise_improvement_v3.sh | pathwise验证，tracker×calibration完整2×2 |
| run_repair_iterative_after_multitask_pathwise_v3.sh | pathwise后单轮三／六候选及两轮三候选 |
| run_repair_first_action_v3.sh | 首步禁向修复 |
| run_repair_candidaterank_after_multitask_v3.sh | multitask后候选排序 |
| run_repair_candidaterank_after_relationset_v3.sh | relation_set后候选排序 |
| create_run.py | 创建独立运行目录 |
| audit_release.py | 发布文件校验、隐私与文档链接检查 |
| review_published_results.py | 无权重核验已发表预测与评分 |

baseline_v3.py是统一基线入口的Python调度层。`resources/`保存下载与准备检查，`analysis/`保存已完成实验的CPU分析，`internal/`保存共享调度后端，`tools/`保存数据与预算工具。辅助脚本不构成额外研究板块。

完整依赖顺序、模型与配置选择见[复现指南](../docs/reproduce.md)。只有使用者明确运行训练或正式评价命令时才启动相应任务。
