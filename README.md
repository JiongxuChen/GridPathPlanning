# GridPathPlanning

单目标6×6网格的语言模型生成、模型验证与反馈修复。主线使用唯一冻结数据协议：G3000＋V1000训练，开发／单错测试／双错测试各G60＋C140＝200独立实例；C140无效80共享修复。基线比较四模型，验证和修复改进默认开发集选出的T5-base。

| 内容 | 文档 | 入口 |
| --- | --- | --- |
| 环境与固定资源 | [阶段一](docs/phase1.md) | scripts/resources/ |
| 执行器、BFS与指标 | [阶段二](docs/phase2.md) | src/baseline/common/executor.py |
| 唯一数据划分与构造 | [阶段三](docs/phase3.md) | python scripts/prepare_data.py |
| 四模型基线 | [阶段四](docs/phase4.md) | bash scripts/run_baseline.sh |
| 路径级多任务验证 | [验证改进](docs/improvement_verify_multitask_pathwise.md) | bash scripts/run_improvement_verify_multitask_pathwise.sh |
| 对应有限轮修复 | [修复改进](docs/improvement_repair_iterative_after_multitask_pathwise.md) | bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh |
| 真实案例 | [逐步轨迹](docs/case_studies.md) | python scripts/analyze_cases.py |

完整指标、开发选择依据与单／双错解释见[全流程结果对照](docs/pipeline_results.md)。

先读[复现指南](docs/reproduce.md)和[文件结构](docs/structure.md)。主线运行只读取data/shared中的4000／200／200／200记录，不从归档导入额外任务样本。生成与修复使用同一冻结G；验证提供tracker×开发校准完整2×2，修复比较单轮三候选、单轮六候选、两轮各三候选及两反馈×两策略。

当前固定测试结果已经查看，不将其表述为新盲测。参数拟合只用开发数据；测试成绩不重新选模型或隐藏负向结果。公开证据保留真实神经输出、概率、执行轨迹和科学指标；资源汇总见results/training_summary.json。公开文件不用于恢复原训练运行。序列化记录内的协议标记和原始方法ID作为不可变来源保留，当前目录及运行入口不带版本后缀。

本仓库不包含预训练／微调权重、日志、推理缓存或归档研究。固定模型可按清单下载；微调权重没有公开下载地址，需按配方训练。已发表指标与压缩逐例证据可直接查阅；正式训练和批量推理由使用者显式启动。

可选尺寸迁移评价见[test_7x7](docs/test_7x7.md)：复用冻结6×6模型及开发校准，在独立的7×7单错／双错G60＋C140上重复基线、验证消融和修复预算实验，不新增训练。

## 快速查阅与核验

Python3.10，依赖与安装命令见[复现指南](docs/reproduce.md)。完成依赖安装后：

```bash
python -m pytest -q
python scripts/review_published_results.py
python scripts/audit_release.py
```

这三项检查无需权重或下载，不启动正式训练或神经推理。逐例证据以JSONL.GZ保存，数据仍为普通JSONL。原结果与从零复现使用不同身份，训练请先创建独立运行目录。

资源来源：[PPNL上游](https://github.com/MohamedAghzal/llms-as-path-planners)、[T5-base](https://huggingface.co/google-t5/t5-base)、[T5-small](https://huggingface.co/google-t5/t5-small)、[Flan-T5-base](https://huggingface.co/google/flan-t5-base)、[Flan-T5-small](https://huggingface.co/google/flan-t5-small)。模型revision与文件SHA256均固定；不随仓库分发第三方权重和上游副本。

7×7尺寸迁移已完成22组实验：T5-base直接生成成功50%，两轮模型反馈修复后70%；C140单／双错联合诊断均96.25%。新增坐标子组仍有明显生成困难，详见[test_7x7](docs/test_7x7.md)。
