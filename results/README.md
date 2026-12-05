# 主线结果

baseline保存四模型；improvement_verify_multitask_pathwise保存两网络和完整2×2；improvement_repair_iterative_after_multitask_pathwise保存single3／single6／iterative3。analysis只存主线案例。

每方法按模型／dev、test_id、test_ood及配置分组；summary为完整指标与分母，cases为逐例证据，metrics为路径，verification为原候选验证，by_error为错误分项，candidate_verification为新候选验证，pool_diagnostics为覆盖／漏选，rounds和costs为逐轮与实际成本。不存在的导出不补造。

科学预测、概率与轨迹保持原值，绑定的序列化标记保留来源意义；目录整理不制造新实验。查看[主线结构](../docs/structure.md)和[案例](../docs/case_studies.md)。

comparison汇总主模型的全流程指标及开发配置选择，pipeline.csv不代替各方法的逐例证据；只读CPU生成入口为python scripts/summarize_pipeline.py，解释见[全流程对照](../docs/pipeline_results.md)。

公开逐例以cases.jsonl.gz、verification_cases.jsonl.gz无损压缩，记录数与哈希见manifests/result_archives.json。运行python scripts/review_published_results.py可在无需权重的情况下复核评分。运行绑定与恢复锁不公开；从零复现会生成新的普通cases目录。training_summary.json提供不含设备身份的成本与训练证据。

`test_7x7/`保存独立尺寸迁移的四模型基线、验证2×2、修复三预算及与6×6的对照；只查阅7×7压缩证据可运行`python scripts/review_published_results.py --methods test_7x7`。
