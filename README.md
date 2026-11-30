# GridPathPlanning

面向6×6单目标网格的语言模型路径生成、路径验证与反馈修复研究。比较T5-small、T5-base、Flan-T5-small、Flan-T5-base四个基线，并以T5-base研究状态提示、集合融合、多任务状态学习及候选排序修复。

仓库提供数据、实现、详细方法说明、CSV／JSON指标和压缩逐例预测。原始预训练权重、微调权重及优化器状态不包含在仓库中；固定检查点获取和从零复现见[复现指南](docs/reproduce.md)。

## 从哪里开始

| 目的 | 入口 |
| --- | --- |
| 理解任务、样本和方法关系 | [研究方案](plan.md)、[实验协议与指标](docs/evaluation_protocol.md) |
| 查阅当前基线和改进结果 | [结果总览](docs/results_overview.md)及下表方法文档 |
| 无权重复核已发表路径评分 | `python scripts/review_published_results.py` |
| 下载固定预训练模型并独立训练 | [完整复现步骤](docs/reproduce.md) |
| 查阅逐例路径、反馈和候选概率 | [复现与结果文件说明](docs/reproduce.md) |

## 两条并列的验证改进路线

两条路线都基于相同baseline v3和T5-base，使用相同训练记录上限、G60＋C140面板、冻结生成器与完整验证／修复指标。它们彼此独立，不存在前置或递进关系。

| 维度 | 状态提示验证（5level） | 多任务验证（multitask） |
| --- | --- | --- |
| 研究问题 | 输入组织和显式状态／关系辅助能改善多少诊断能力？ | 模型内部状态学习、递推结构及开发校准能改善多少诊断能力？ |
| 设计 | format、state、relation、rule_facts、relation_set五配置 | multitask＋tracker＋calibrated，tracker×校准2×2消融 |
| 状态来源 | 程序提供不同程度的未检查状态、关系或规则事实，边界逐项披露 | 以模型预测状态为核心，不在输入直接给出正确中间状态或碰撞事实 |
| 代表配置 | relation_set：关系文本＋学习式数值集合融合 | tracker＋开发四偏置校准 |
| 对应修复 | relation_set后grammar／hard候选排序 | multitask后首步禁向及grammar／hard候选排序 |
| 详细文档 | [5level](docs/improvement_verify_5level_v3.md) | [multitask](docs/improvement_verify_multitask_v3.md) |

两者输入辅助程度、架构和优化不同；成绩差异不能全部归因于单个注意力、tracker或校准操作。修复比较保持相同G和候选预算，分别解释诊断与候选复核的贡献。

## 方法与实验

| 方法 | 数据与训练 | 文档 |
| --- | --- | --- |
| baseline v3 | G3000＋V1000；开发／测试G60＋C140，invalid80共享修复 | [数据](docs/phase3_v3.md)、[方法与结果](docs/phase4_v3.md) |
| 状态提示验证（5level）v3 | 前四配置＋关系辅助与可学习集合融合 | [方法与结果](docs/improvement_verify_5level_v3.md) |
| 多任务验证（multitask）v3 | multitask＋tracker＋开发校准，2×2消融 | [方法与结果](docs/improvement_verify_multitask_v3.md) |
| 首步禁向修复 v3 | 根据首错反馈局部约束，单候选对照 | [方法与结果](docs/improvement_repair_first_action_v3.md) |
| multitask后候选排序修复 v3 | grammar／hard三候选，冻结multitask复核 | [方法与结果](docs/improvement_repair_candidaterank_after_multitask_v3.md) |
| relation_set后候选排序修复 v3 | 相同候选协议，换用relation_set复核 | [方法与结果](docs/improvement_repair_candidaterank_after_relationset_v3.md) |

当前评价协议为G60＋C140。每套开发、单错测试和双错测试各200独立记录：G60生成，C140验证（60有效＋80无效），其中80无效候选同时用于修复，每类错误20条。G派生验证和修复不增加独立样本。训练总量G3000＋V1000，各子集最多三遍；Part 2不重训生成模型。

## 主要发现

- T5-base的baseline v3共享测试G直接成功47/60，单错C140验证Macro-F1为0.5623，空间诊断是主要弱项。
- multitask＋tracker＋校准使单错／双错C140 Macro-F1均达到0.9481；测试G首错联合13/13，但仍误报6条原有效路径。
- relation_set在三套C140及G派生验证上均正确；这使用了程序计算的未检查位移与障碍相对坐标，不能解读成无辅助的完整空间推理。
- relation_set后候选排序hard在单错／双错无效80上成功69/80、68/80；multitask对应为61/80、60/80。共享测试G两条路线均成功51/60，未破坏原有效路径；剩余失败主要受候选覆盖限制。

更多调用、程序信息辅助和神经架构变化分别披露。两个测试面板G60共享原题，不能按120条独立自然生成样本解释。测试已在项目探索中反复查看，结果属于固定面板配对评价，不宣称新盲测。不同面板分母应分别说明；只对相同协议和样本进行方法增益比较。

## 环境与快速检查

Python 3.10、PyTorch 2.5.1、Transformers 4.40.1；完整依赖见requirements文件。正式训练需要支持所选精度且显存充足的CUDA GPU，具体型号不限。CPU可用于查阅、单元测试和已发表路径评分复核。

```bash
conda create -n gridpath python=3.10 pip -y
conda activate gridpath
# 根据CUDA兼容性安装PyTorch；下面为CUDA 12.1构建示例
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt safetensors==0.8.0
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q
python scripts/review_published_results.py
```

脚本通过PATH中的`conda`启动环境；可用`GRIDPATH_CONDA`、`GRIDPATH_ENV`设置自己的环境。详细资源与执行器准备见[phase1](docs/phase1.md)、[phase2](docs/phase2.md)。所有训练和批量推理由使用者显式启动。

## 目录

`src/`实现，`configs/`固定配方，`data/`数据与蓝图，`scripts/`入口，`tests/`CPU测试，`docs/`完整方法与分析，`results/`发表指标和压缩逐例证据，`manifests/`固定模型来源、数据说明及证据校验清单。

已发表证据与重新训练使用不同运行身份。公开化修改了通用路径和文档，历史指纹仅说明原实验来源；不能用它替代新运行的源码校验。代码中的相对兼容名称用于共享模块导入，公开入口统一使用文档中的版本化名称。
