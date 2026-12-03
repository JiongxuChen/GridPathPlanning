# 项目文件架构与逐文件说明

## 1. 阅读入口

本仓库包含baseline v3及其验证／修复改进。四模型基线使用相同数据与评价协议；改进默认T5-base，并保留其他模型接口。理解方法和数值结果可先阅读[项目说明](../README.md)、[结果总览](results_overview.md)，实际运行按[复现指南](reproduce.md)执行。

本文说明发布文件的职责。第8节逐项列出所有公开文件；重复的模型／分区结果按方法分组，折叠显示完整路径。Git元数据、Python缓存与本地安装产物不属于项目文件索引。

## 2. 顶层目录

```text
.
├── README.md                  项目与结果入口
├── plan.md                    研究方案与约束
├── pyproject.toml             Python打包和测试设置
├── requirements*.txt          依赖与版本快照
├── configs/                   固定训练、方法和评价配方
├── data/
│   ├── construction/          确定性构造的环境预留ID
│   └── v3/shared/             冻结训练与三套评价数据
├── src/gridpath/
│   ├── core/                  网格、执行器、BFS、指标及共享神经组件
│   ├── baseline/              基线及中立训练／数据适配
│   ├── verification/          状态提示、多任务和pathwise验证
│   ├── repair/                单候选、候选排序及有限轮修复
│   └── layout.json            逻辑路径与物理分组映射
├── scripts/                   公开运行入口与辅助脚本
├── tests/                     CPU回归与协议检查
├── docs/                      阶段、方法、实验结果与复现说明
├── results/                   指标、比较与压缩逐例证据
└── manifests/                 固定来源与数据／文件校验清单
```

`models/`、`checkpoints/`、`logs/`和`third_party/`是运行时目录，按需下载或生成，不随仓库发布。公开结果直接采用`results/<方法名>/`，没有额外的`improvements/`层，也不使用无版本结果链接别名。

## 3. 模块与方法依赖

```mermaid
flowchart TD
    A[固定预训练资源与G3000/V1000] --> B[baseline v3：独立训练G和朴素V]
    B --> C[状态提示五配置验证]
    B --> D[multitask：tracker × calibration]
    B --> E[pathwise：独立网络与2×2消融]
    D --> F[首步禁向修复]
    F --> G[multitask后三候选排序]
    C --> H[relation_set后三候选排序]
    E --> I[pathwise后有限轮候选修复]
```

三条验证研究并列，baseline不依赖任何改进。所有修复使用冻结的baseline G，不新增生成／修复训练；只有所接验证器不同。multitask后三候选排序读取首步禁向实验的单候选参照；relation_set后的排序共享候选代码，不要求先完成multitask结果。pathwise后有限轮修复直接读取baseline初始G和pathwise完整验证器，不依赖另一修复实验。

每套评价为G60＋C140共200独立记录；C140的80条无效同时验证与修复。各路线、模型与轮次是同一输入的比较视图，不叠加为独立样本。训练数据、开发校准数据、测试评价分工见[阶段三](phase3_v3.md)及[评价协议](evaluation_protocol.md)。

## 4. 源码分组约定

公开导入保持`gridpath.executor`、`gridpath.baseline_v3`等形式；物理文件按core／baseline／verification／repair分组。`src/gridpath/__init__.py`设置包搜索路径，`layout.json`让来源清单找到对应物理文件。

| 目录／模块 | 职责 |
| --- | --- |
| core/ | 严格执行、最短路真值、数据身份、指标、提示与通用训练／推理 |
| core/planning/ | 原子扰动构造、逐步六类神经标注、特征协议及预测聚合 |
| baseline/baseline_v3/ | 当前基线的训练、调用位账本、评价、开发选择及重放 |
| baseline/experiments/ | 验证架构共用的中立适配接口；training／evaluation指向当前基线引擎 |
| baseline/baselines/ | 共同反馈修复与分组路径解析 |
| verification/verify_levels/、verify_set/、verify_v3/ | 五等级输入、集合融合网络及统一G60＋C140评价 |
| verification/coordinate_verifier/ | 无tracker的神经坐标头，以及共享坐标监督／损失 |
| verification/verify_multitask_tracker/ | 学习式位移递推、空间头及独立训练 |
| verification/verify_multitask_calibrated/ | 冻结网络的四偏置开发校准与零偏置对照 |
| verification/multitask_study/、multitask_study_v3/ | multitask四组调度、统一索引和结果汇总 |
| verification/verify_multitask_pathwise_v3/ | pathwise损失、tracker训练和原始分数／校准工具 |
| verification/pathwise_study_v3/ | 独立无tracker训练及pathwise完整2×2评价 |
| repair/repair_first_action_v3/ | 单次前缀续写、动作语法与首步禁向 |
| repair/repair_candidaterank_after_*_v3/ | grammar／hard三候选生成、神经排序及各后端评价 |
| repair/repair_iterative_after_multitask_pathwise_v3/ | 独立的single3／single6／iterative3、工作路径推进和保留路径保护 |

执行器和BFS用于构造标签、离线评分或明确标注的执行器反馈分支。模型验证分支不以执行器替代预测；状态提示各等级的程序辅助程度在[五等级文档](improvement_verify_5level_v3.md)中单独披露。多任务和pathwise的训练标签与推理特征分离。

## 5. 配置、固定数据与清单

`configs/`决定网络、损失、三遍预算、解码、校准及候选策略；`manifests/`记录这些输入与证据的来源和哈希。配置与结果中的格式版本号属于序列化协议，应与实验目录版本分别理解。

| 数据文件 | 用途 |
| --- | --- |
| train_generate.jsonl | 3000条生成训练记录 |
| train_verify.jsonl | 1000条验证训练记录 |
| `<split>_generate.jsonl` | 60个生成输入 |
| `<split>_verify.jsonl` | C140固定验证候选 |
| `<split>_repair_seeds.jsonl` | C140中同ID无效80条视图 |
| `<split>_samples.jsonl` | 200独立样本的统一清单 |
| `<split>_records.jsonl` | 820个最大调用位及共享父实例 |

`split`为dev、test_id或test_ood。单错／双错测试共享环境和G题目，有效C相同，无效C分别施加一次／两次独立原子扰动；两套G60不等于120道不同生成题。`context.json`只含构造预留ID，不构成额外训练或评价记录。

## 6. 结果组织与查阅方法

| 路径 | 用途 |
| --- | --- |
| results/v3/ | 四模型基线与开发选择 |
| results/improvement_verify_5level_v3/ | 五配置比较汇总 |
| results/improvement_verify_format_v3/等 | 各配置的标准报告与逐例证据 |
| results/improvement_verify_multitask_v3/ | multitask主线与2×2统一索引 |
| results/improvement_verify_multitask_no_tracker_v3/ | 无tracker且未校准的源结果 |
| results/improvement_verify_multitask_no_tracker_calibrated_v3/ | 同一无tracker网络校准后的结果 |
| results/improvement_verify_multitask_tracker_v3/等 | tracker网络、校准／零偏置及可用的额外消融证据 |
| results/improvement_verify_multitask_pathwise_v3/ | pathwise四组结果、calibration证据与raw源分数 |
| results/improvement_repair_*_v3/ | 单候选、候选排序和pathwise后有限轮修复 |

统一索引、各源网络与校准后报告有各自职责；它们共享预测或权重来源时不能重复计作独立训练。查具体结果先看方法根目录的summary／metrics／verification，再到模型／分区／选项目录读取summary.json和压缩逐例。各CSV栏目在对应方法文档定义，缺失文件表示该方法不导出此项。

`cases.jsonl.gz`与`verification_cases.jsonl.gz`是逐行JSON的无损压缩证据，不是训练缓存。`manifests/result_archives.json`提供记录数与哈希；CPU核验使用`python scripts/review_published_results.py`。需要重新训练时先建立独立运行目录，不能把公开预测当成新运行缓存。原报告指纹保留来源意义，公开源码整理后的身份单独记录。

## 7. 运行与维护边界

公开Shell入口负责Conda、根目录定位和日志；`scripts/internal/`组织训练／评价CLI，`scripts/resources/`处理固定下载和准备检查，`scripts/analysis/`分析一个完整运行目录中的保存预测。后者可能要求该运行自己的绑定或权重；无权重查阅公开压缩证据统一使用review_published_results.py。

`tests/`使用CPU小网络、合成预测或确定性数据检查实现契约，不代替正式模型性能。README、方法文档与复现指南说明执行顺序；本文件只解释文件职责。公开文件增删后，应同步本文与`manifests/public_repository.json`，再运行`python scripts/audit_release.py`检查链接、隐私和文件清单。

## 8. 完整逐文件索引

以下路径均相对仓库根目录，点击可直接查看文件。结果按方法折叠；索引覆盖发布文件，不列运行时权重、日志、缓存或Git内部文件。

索引共 **856 个文件**。

<details>
<summary>根目录（6个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [.gitignore](../.gitignore) | 排除权重、检查点、日志、推理缓存、密钥和Python临时文件。 |
| [README.md](../README.md) | 项目总入口：任务、方法关系、主要结果、安装和复现导航。 |
| [plan.md](../plan.md) | 研究推进方案、训练限制、方法设计及评价原则。 |
| [pyproject.toml](../pyproject.toml) | Python项目元数据、构建系统、包发现与pytest配置。 |
| [requirements-lock.txt](../requirements-lock.txt) | 实验环境的依赖版本快照，用于核对软件差异。 |
| [requirements.txt](../requirements.txt) | 项目直接依赖及适用版本。 |

</details>

<details>
<summary>docs/（15个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [docs/evaluation_protocol.md](../docs/evaluation_protocol.md) | 评价协议与指标：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_repair_candidaterank_after_multitask_v3.md](../docs/improvement_repair_candidaterank_after_multitask_v3.md) | 修复改进：多任务验证后的候选排序：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_repair_candidaterank_after_relationset_v3.md](../docs/improvement_repair_candidaterank_after_relationset_v3.md) | 修复改进：关系集合验证后的候选排序：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_repair_first_action_v3.md](../docs/improvement_repair_first_action_v3.md) | 修复改进：首错反馈引导的首步禁向：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_repair_iterative_after_multitask_pathwise_v3.md](../docs/improvement_repair_iterative_after_multitask_pathwise_v3.md) | 修复改进 v3：pathwise验证后的有限轮候选修复：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_verify_5level_v3.md](../docs/improvement_verify_5level_v3.md) | 验证改进：五种状态提示与集合融合配置：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_verify_multitask_pathwise_v3.md](../docs/improvement_verify_multitask_pathwise_v3.md) | 验证改进 v3：面向整条路径的多任务诊断：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/improvement_verify_multitask_v3.md](../docs/improvement_verify_multitask_v3.md) | 验证改进 v3：多任务状态学习、可学习递推与分数校准：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/phase1.md](../docs/phase1.md) | 阶段一：环境、固定模型与上游资源：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/phase2.md](../docs/phase2.md) | 阶段 2：单目标执行器、BFS 与统一评分规则：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/phase3_v3.md](../docs/phase3_v3.md) | 阶段三 v3：G60＋C140 的开发与测试数据协议：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/phase4_v3.md](../docs/phase4_v3.md) | 阶段四 v3：四模型生成、朴素验证与共享候选修复：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/reproduce.md](../docs/reproduce.md) | v3主线复现指南：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/results_overview.md](../docs/results_overview.md) | 结果总览：范围、设计、执行步骤及适用的指标／结果说明。 |
| [docs/structure.md](../docs/structure.md) | 项目结构、模块依赖、文件用途与完整逐文件索引（本文）。 |

</details>

<details>
<summary>configs/（20个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [configs/README.md](../configs/README.md) | 固定配方与方法配置的导航。 |
| [configs/baselines/models.yaml](../configs/baselines/models.yaml) | 四个基线的模型键、预训练ID、固定revision与本地资源目录。 |
| [configs/experiment_v3.yaml](../configs/experiment_v3.yaml) | 4000训练记录、G60＋C140面板、三遍上限、seed和全局资源限制。 |
| [configs/improvement_repair_candidaterank_after_multitask_v3.yaml](../configs/improvement_repair_candidaterank_after_multitask_v3.yaml) | multitask后grammar／hard三候选、按任务固定选择器及接受条件。 |
| [configs/improvement_repair_candidaterank_after_relationset_v3.yaml](../configs/improvement_repair_candidaterank_after_relationset_v3.yaml) | relation_set后相同三候选修复协议及来源绑定。 |
| [configs/improvement_repair_first_action_v3.yaml](../configs/improvement_repair_first_action_v3.yaml) | 提示／前缀／语法／首步禁向的单候选修复方案。 |
| [configs/improvement_repair_iterative_after_multitask_pathwise_v3.yaml](../configs/improvement_repair_iterative_after_multitask_pathwise_v3.yaml) | pathwise后single3／single6／iterative3的候选、轮次、选择和停止预算。 |
| [configs/improvement_verify_multitask.yaml](../configs/improvement_verify_multitask.yaml) | 多任务2×2研究的共享调度配方及开发校准目标。 |
| [configs/improvement_verify_multitask_pathwise_v3.yaml](../configs/improvement_verify_multitask_pathwise_v3.yaml) | tracker分支的pathwise决定位置／最难合法位置损失与源概率配置。 |
| [configs/improvement_verify_multitask_v3.yaml](../configs/improvement_verify_multitask_v3.yaml) | 多任务研究的公开v3名称、后端绑定和默认四组消融。 |
| [configs/pathwise_study_v3.yaml](../configs/pathwise_study_v3.yaml) | 独立pathwise方法的tracker×calibration四组方案、训练和评价协议。 |
| [configs/project.json](../configs/project.json) | 资源镜像、固定上游commit和通用项目设置。 |
| [configs/v3/training.yaml](../configs/v3/training.yaml) | 朴素基线G／V的优化、解码、检查点与任务配置。 |
| [configs/verify_4level.yaml](../configs/verify_4level.yaml) | format／state／relation／rule_facts共用的结构化验证训练配方。 |
| [configs/verify_4level_v3.yaml](../configs/verify_4level_v3.yaml) | 前四种状态提示接入baseline v3的评价协议。 |
| [configs/verify_5level_v3.yaml](../configs/verify_5level_v3.yaml) | relation_set集合融合网络的独立训练与五配置比较设置。 |
| [configs/verify_multitask.yaml](../configs/verify_multitask.yaml) | 无tracker坐标辅助验证网络与no_aux消融的共享训练配方。 |
| [configs/verify_multitask_calibrated_v3.yaml](../configs/verify_multitask_calibrated_v3.yaml) | 冻结tracker网络的开发四偏置校准及零偏置评价设置。 |
| [configs/verify_multitask_tracker_v3.yaml](../configs/verify_multitask_tracker_v3.yaml) | 可学习位移递推、空间辅助头及其损失和优化设置。 |
| [configs/verify_multitask_v3.yaml](../configs/verify_multitask_v3.yaml) | 独立坐标辅助网络接入v3评价的配置。 |

</details>

<details>
<summary>data/（18个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [data/construction/context.json](../data/construction/context.json) | 确定性候选采样的环境／布局预留ID集合；不是额外模型输入—输出记录。 |
| [data/v3/shared/dev_generate.jsonl](../data/v3/shared/dev_generate.jsonl) | G60生成题目；派生验证／修复共享原候选。 |
| [data/v3/shared/dev_records.jsonl](../data/v3/shared/dev_records.jsonl) | 820个评价调用位与独立父实例的对应；不是820条独立样本。 |
| [data/v3/shared/dev_repair_seeds.jsonl](../data/v3/shared/dev_repair_seeds.jsonl) | C140无效80条的同ID视图；供四种修复共同使用，不增加独立样本。 |
| [data/v3/shared/dev_samples.jsonl](../data/v3/shared/dev_samples.jsonl) | G60＋C140的200条独立任务记录清单。 |
| [data/v3/shared/dev_verify.jsonl](../data/v3/shared/dev_verify.jsonl) | C140固定验证候选，60有效／80无效。 |
| [data/v3/shared/test_id_generate.jsonl](../data/v3/shared/test_id_generate.jsonl) | G60生成题目；派生验证／修复共享原候选。 |
| [data/v3/shared/test_id_records.jsonl](../data/v3/shared/test_id_records.jsonl) | 820个评价调用位与独立父实例的对应；不是820条独立样本。 |
| [data/v3/shared/test_id_repair_seeds.jsonl](../data/v3/shared/test_id_repair_seeds.jsonl) | C140无效80条的同ID视图；供四种修复共同使用，不增加独立样本。 |
| [data/v3/shared/test_id_samples.jsonl](../data/v3/shared/test_id_samples.jsonl) | G60＋C140的200条独立任务记录清单。 |
| [data/v3/shared/test_id_verify.jsonl](../data/v3/shared/test_id_verify.jsonl) | C140固定验证候选，60有效／80无效。 |
| [data/v3/shared/test_ood_generate.jsonl](../data/v3/shared/test_ood_generate.jsonl) | G60生成题目；派生验证／修复共享原候选。 |
| [data/v3/shared/test_ood_records.jsonl](../data/v3/shared/test_ood_records.jsonl) | 820个评价调用位与独立父实例的对应；不是820条独立样本。 |
| [data/v3/shared/test_ood_repair_seeds.jsonl](../data/v3/shared/test_ood_repair_seeds.jsonl) | C140无效80条的同ID视图；供四种修复共同使用，不增加独立样本。 |
| [data/v3/shared/test_ood_samples.jsonl](../data/v3/shared/test_ood_samples.jsonl) | G60＋C140的200条独立任务记录清单。 |
| [data/v3/shared/test_ood_verify.jsonl](../data/v3/shared/test_ood_verify.jsonl) | C140固定验证候选，60有效／80无效。 |
| [data/v3/shared/train_generate.jsonl](../data/v3/shared/train_generate.jsonl) | 冻结G3000训练输入—最短动作路径记录。 |
| [data/v3/shared/train_verify.jsonl](../data/v3/shared/train_verify.jsonl) | 冻结V1000训练记录；500有效／500无效，包含首错标签。 |

</details>

<details>
<summary>src/（128个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [src/README.md](../src/README.md) | 源码模块与导入结构说明。 |
| [src/gridpath/__init__.py](../src/gridpath/__init__.py) | 公开Python包入口；注册物理分组搜索路径并导出执行器与网格类型。 |
| [src/gridpath/baseline/baseline_v3/__init__.py](../src/gridpath/baseline/baseline_v3/__init__.py) | 包入口和方法／标签／选项注册。独立baseline v3；G60+C140评价，G3000/V1000各三遍，不依赖improvement。 |
| [src/gridpath/baseline/baseline_v3/cli.py](../src/gridpath/baseline/baseline_v3/cli.py) | v3独立入口：四模型、G60+C140、C-invalid80共用四路修复。 |
| [src/gridpath/baseline/baseline_v3/config.py](../src/gridpath/baseline/baseline_v3/config.py) | 方法配置、实际源码指纹与三遍预算；基线不访问改进配置或产物。 |
| [src/gridpath/baseline/baseline_v3/data.py](../src/gridpath/baseline/baseline_v3/data.py) | G60+C140：200独立记录；同一C-invalid80共享验证和四路修复。 |
| [src/gridpath/baseline/baseline_v3/evaluation.py](../src/gridpath/baseline/baseline_v3/evaluation.py) | v3评价/CPU重放：C140验证与invalid80四路修复共享预测，无性能门槛。 |
| [src/gridpath/baseline/baseline_v3/ledger.py](../src/gridpath/baseline/baseline_v3/ledger.py) | 独立样本≤200；派生验证和共享方法输入只计调用，不重复占样本配额。 |
| [src/gridpath/baseline/baseline_v3/preparation.py](../src/gridpath/baseline/baseline_v3/preparation.py) | CPU准备：构造/审计数据、检查本地分词与磁盘；不训练、不运行模型前向。 |
| [src/gridpath/baseline/baseline_v3/training.py](../src/gridpath/baseline/baseline_v3/training.py) | 从原始检查点训练G/两种V，固定三遍末权重；没有性能门槛或best搜索。 |
| [src/gridpath/baseline/baseline_v3/verifiers.py](../src/gridpath/baseline/baseline_v3/verifiers.py) | 朴素序列到序列验证；不使用逐步结构化改进或执行器预测。 |
| [src/gridpath/baseline/baselines/__init__.py](../src/gridpath/baseline/baselines/__init__.py) | 包入口和方法／标签／选项注册。阶段四基线的公共工具与来源迁移审计。 |
| [src/gridpath/baseline/baselines/feedback.py](../src/gridpath/baseline/baselines/feedback.py) | 生成—验证—修复共有流程；朴素与结构化验证器共用相同修复及汇总逻辑。 |
| [src/gridpath/baseline/baselines/layout.py](../src/gridpath/baseline/baselines/layout.py) | 项目路径解析：分组实现、共享来源与稳定导入接口。 |
| [src/gridpath/baseline/experiments/__init__.py](../src/gridpath/baseline/experiments/__init__.py) | 包入口和方法／标签／选项注册。基线与改进共用的中立实验基础设施，性能不设门槛。 |
| [src/gridpath/baseline/experiments/config.py](../src/gridpath/baseline/experiments/config.py) | 验证架构共用的当前基线配置接口。 |
| [src/gridpath/baseline/experiments/data.py](../src/gridpath/baseline/experiments/data.py) | 当前任务的序列化、逐步标签与冻结构造输入。 |
| [src/gridpath/baseline/experiments/evaluation.py](../src/gridpath/baseline/experiments/evaluation.py) | 当前基线与验证架构共用的运行模块。 |
| [src/gridpath/baseline/experiments/training.py](../src/gridpath/baseline/experiments/training.py) | 当前基线与验证架构共用的运行模块。 |
| [src/gridpath/baseline/experiments/verifiers.py](../src/gridpath/baseline/experiments/verifiers.py) | 方法适配：基线分支不导入结构化模型，不读取另一方法的产物。 |
| [src/gridpath/core/bfs.py](../src/gridpath/core/bfs.py) | 仅用于数据审计和评估的四邻域最短路，不参与模型推理。 |
| [src/gridpath/core/corruptions.py](../src/gridpath/core/corruptions.py) | 在原路径坐标系中施加受控错误，并保存可复算的反事实编辑。 |
| [src/gridpath/core/data_schema.py](../src/gridpath/core/data_schema.py) | 环境标识、布局归属与网格序列化的稳定数据协议。 |
| [src/gridpath/core/evaluation.py](../src/gridpath/core/evaluation.py) | 通用路径评价：执行器验证、单次提示修复与前缀续写，以及细粒度指标。 |
| [src/gridpath/core/executor.py](../src/gridpath/core/executor.py) | 保留官方完整序列终点语义，显式补充严格词法和首次错误轨迹。 |
| [src/gridpath/core/inference.py](../src/gridpath/core/inference.py) | T5严格解码与完整序列评分；不清洗特殊token，不自动截断。 |
| [src/gridpath/core/metrics.py](../src/gridpath/core/metrics.py) | 明确记录分母的离线指标，不调用规划器或真实标签生成器。 |
| [src/gridpath/core/official.py](../src/gridpath/core/official.py) | 仅为离线一致性检查加载固定上游函数，不运行其顶层批处理。 |
| [src/gridpath/core/planning/__init__.py](../src/gridpath/core/planning/__init__.py) | 包入口和方法／标签／选项注册。结构化状态表示、神经逐步验证与离线事件构造组件。 |
| [src/gridpath/core/planning/events.py](../src/gridpath/core/planning/events.py) | 一次原子扰动≠一次token编辑；往返块两动作相互约束，OOD为两次独立事件。 |
| [src/gridpath/core/planning/model.py](../src/gridpath/core/planning/model.py) | 预训练T5编码器＋六类标注头；类别与首次失败均来自神经预测。 |
| [src/gridpath/core/planning/protocol.py](../src/gridpath/core/planning/protocol.py) | 推理表示与预测聚合；不调用执行器、不读取标签、不检查环境合法性。 |
| [src/gridpath/core/planning/verification.py](../src/gridpath/core/planning/verification.py) | 语言模型验证推理及离线评分；predict不调用执行器或真值。 |
| [src/gridpath/core/prompts.py](../src/gridpath/core/prompts.py) | 固定boundary表示；不读取参考动作、标签或最短距离。 |
| [src/gridpath/core/resources.py](../src/gridpath/core/resources.py) | 单 GPU 共用的保守 wall-time 账本和会话时间上限。 |
| [src/gridpath/core/task_prompts.py](../src/gridpath/core/task_prompts.py) | 普通网格描述＋候选；不包含位移轨迹、障碍偏移或逐步标签。 |
| [src/gridpath/core/training_config.py](../src/gridpath/core/training_config.py) | 统一IO、哈希与当前四模型注册；不包含历史实验调度。 |
| [src/gridpath/core/training_helpers.py](../src/gridpath/core/training_helpers.py) | 通用训练与原子快照工具。 |
| [src/gridpath/core/types.py](../src/gridpath/core/types.py) | 网格、坐标与四类执行错误的统一定义。 |
| [src/gridpath/layout.json](../src/gridpath/layout.json) | 逻辑源码／脚本路径到物理分组目录的映射；用于来源指纹定位。 |
| [src/gridpath/repair/repair_candidaterank_after_multitask_v3/__init__.py](../src/gridpath/repair/repair_candidaterank_after_multitask_v3/__init__.py) | 包入口和方法／标签／选项注册。两种生成策略，按任务固定选择器，不做开发选型。 |
| [src/gridpath/repair/repair_candidaterank_after_multitask_v3/experiment.py](../src/gridpath/repair/repair_candidaterank_after_multitask_v3/experiment.py) | 冻结G/V候选与反馈，单次修复消融；开发/单错/双错共用G60+C140。 |
| [src/gridpath/repair/repair_candidaterank_after_multitask_v3/predictor.py](../src/gridpath/repair/repair_candidaterank_after_multitask_v3/predictor.py) | 确定性修复解码、动作／token预算、约束检查和权重身份绑定缓存。 |
| [src/gridpath/repair/repair_candidaterank_after_multitask_v3/selection.py](../src/gridpath/repair/repair_candidaterank_after_multitask_v3/selection.py) | 神经选择器不读取执行器结果；覆盖统计由外层离线评分。 |
| [src/gridpath/repair/repair_candidaterank_after_relationset_v3/__init__.py](../src/gridpath/repair/repair_candidaterank_after_relationset_v3/__init__.py) | 包入口和方法／标签／选项注册。两种生成策略，按任务固定选择器，不做开发选型。 |
| [src/gridpath/repair/repair_candidaterank_after_relationset_v3/experiment.py](../src/gridpath/repair/repair_candidaterank_after_relationset_v3/experiment.py) | 冻结G/V候选与反馈，单次修复消融；开发/单错/双错共用G60+C140。 |
| [src/gridpath/repair/repair_candidaterank_after_relationset_v3/predictor.py](../src/gridpath/repair/repair_candidaterank_after_relationset_v3/predictor.py) | 确定性修复解码、动作／token预算、约束检查和权重身份绑定缓存。 |
| [src/gridpath/repair/repair_candidaterank_after_relationset_v3/selection.py](../src/gridpath/repair/repair_candidaterank_after_relationset_v3/selection.py) | 复用相同候选排序协议；验证后端独立绑定。 |
| [src/gridpath/repair/repair_first_action_v3/__init__.py](../src/gridpath/repair/repair_first_action_v3/__init__.py) | 包入口和方法／标签／选项注册。首错反馈引导的首步禁向；独立实验，不修改冻结的验证和基线实现。 |
| [src/gridpath/repair/repair_first_action_v3/constraints.py](../src/gridpath/repair/repair_first_action_v3/constraints.py) | 动作token语法约束、前缀树和首步禁向回调；不读取网格合法性。 |
| [src/gridpath/repair/repair_first_action_v3/experiment.py](../src/gridpath/repair/repair_first_action_v3/experiment.py) | 冻结G/V候选与反馈，单次修复消融；开发/单错/双错共用G60+C140。 |
| [src/gridpath/repair/repair_first_action_v3/policy.py](../src/gridpath/repair/repair_first_action_v3/policy.py) | 根据提供的验证标签保留前缀、构造续写请求并处理跳过／接口失败。 |
| [src/gridpath/repair/repair_first_action_v3/predictor.py](../src/gridpath/repair/repair_first_action_v3/predictor.py) | 确定性修复解码、动作／token预算、约束检查和权重身份绑定缓存。 |
| [src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/__init__.py](../src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/__init__.py) | 包入口和方法／标签／选项注册。冻结pathwise完整验证器后的有限轮候选修复。 |
| [src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/experiment.py](../src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/experiment.py) | 新建方法独立读写；既有来源只读，正式CUDA任务由用户启动。 |
| [src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/policy.py](../src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/policy.py) | 有限轮工作路径与最终保留路径的独立维护、候选排序、停止与接受策略。 |
| [src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/predictor.py](../src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/predictor.py) | 确定性修复解码、动作／token预算、约束检查和权重身份绑定缓存。 |
| [src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/source.py](../src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/source.py) | 只读baseline v3原G与pathwise main预测；不依赖其他修复实验。 |
| [src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/verifier.py](../src/gridpath/repair/repair_iterative_after_multitask_pathwise_v3/verifier.py) | 新候选使用冻结pathwise main同一BF16前向＋保存概率的四偏置解码。 |
| [src/gridpath/verification/coordinate_verifier/__init__.py](../src/gridpath/verification/coordinate_verifier/__init__.py) | 包入口和方法／标签／选项注册。同记录内学习空间状态与诊断，不向推理输入注入程序状态。 |
| [src/gridpath/verification/coordinate_verifier/config.py](../src/gridpath/verification/coordinate_verifier/config.py) | 主方法与消融各自独立训练；不改动任何既有实验指纹。 |
| [src/gridpath/verification/coordinate_verifier/model.py](../src/gridpath/verification/coordinate_verifier/model.py) | T5编码器＋预测坐标的可微融合＋诊断头；没有几何执行规则。 |
| [src/gridpath/verification/coordinate_verifier/objective.py](../src/gridpath/verification/coordinate_verifier/objective.py) | 恢复路径内均衡诊断损失；同记录坐标辅助按路径平均，不放大长前缀。 |
| [src/gridpath/verification/coordinate_verifier/preparation.py](../src/gridpath/verification/coordinate_verifier/preparation.py) | CPU检查冻结数据、辅助标签、输入长度、磁盘及共享GPU预算。 |
| [src/gridpath/verification/coordinate_verifier/reporting.py](../src/gridpath/verification/coordinate_verifier/reporting.py) | 多任务与no_aux配对比较；同样本、同G、同主损失，仅辅助监督权重不同。 |
| [src/gridpath/verification/coordinate_verifier/runtime.py](../src/gridpath/verification/coordinate_verifier/runtime.py) | 只在独立进程作用域适配训练/评价，保持旧实验源码不变。 |
| [src/gridpath/verification/coordinate_verifier/targets.py](../src/gridpath/verification/coordinate_verifier/targets.py) | 仅构造训练/离线评分标签；不得在模型预测时调用。 |
| [src/gridpath/verification/coordinate_verifier/verification.py](../src/gridpath/verification/coordinate_verifier/verification.py) | 一次神经前向同时预测状态与诊断；没有执行器或坐标真值输入。 |
| [src/gridpath/verification/multitask_study/__init__.py](../src/gridpath/verification/multitask_study/__init__.py) | 包入口和方法／标签／选项注册。多任务验证主线与配对消融的统一入口；冻结后端保留训练身份。 |
| [src/gridpath/verification/multitask_study/cli.py](../src/gridpath/verification/multitask_study/cli.py) | 多任务＋tracker＋calibrated统一流程；正式任务仅由显式命令启动。 |
| [src/gridpath/verification/multitask_study/config.py](../src/gridpath/verification/multitask_study/config.py) | 仅为新消融建立校准身份；旧网络、源码与模型锁均只读复用。 |
| [src/gridpath/verification/multitask_study/model.py](../src/gridpath/verification/multitask_study/model.py) | 冻结原网络，仅以FP32平移最终分数，避免BF16头量化校准偏置。 |
| [src/gridpath/verification/multitask_study/reporting.py](../src/gridpath/verification/multitask_study/reporting.py) | 统一研究索引、标准CSV及严格同候选的主线/消融比较。 |
| [src/gridpath/verification/multitask_study/runtime.py](../src/gridpath/verification/multitask_study/runtime.py) | 新校准消融接入原有v3全部指标、共享候选与四路修复。 |
| [src/gridpath/verification/multitask_study/verification.py](../src/gridpath/verification/multitask_study/verification.py) | 统一新消融的神经预测；无tracker时不构造状态或数值几何通道。 |
| [src/gridpath/verification/multitask_study_v3/__init__.py](../src/gridpath/verification/multitask_study_v3/__init__.py) | 包入口和方法／标签／选项注册。v3主线对外命名；冻结后端ID与源码指纹保持不变。 |
| [src/gridpath/verification/pathwise_study_v3/__init__.py](../src/gridpath/verification/pathwise_study_v3/__init__.py) | 包入口和方法／标签／选项注册。独立pathwise方法：tracker × calibration的完整2×2消融。 |
| [src/gridpath/verification/pathwise_study_v3/cli.py](../src/gridpath/verification/pathwise_study_v3/cli.py) | 独立pathwise方法的tracker × calibration四组消融。 |
| [src/gridpath/verification/pathwise_study_v3/config.py](../src/gridpath/verification/pathwise_study_v3/config.py) | 独立研究入口；已完成tracker训练身份与所有旧实验均保持只读。 |
| [src/gridpath/verification/pathwise_study_v3/network.py](../src/gridpath/verification/pathwise_study_v3/network.py) | 无tracker：格式输入、独立神经坐标头与同一个pathwise诊断目标。 |
| [src/gridpath/verification/pathwise_study_v3/reporting.py](../src/gridpath/verification/pathwise_study_v3/reporting.py) | pathwise内部2×2消融、逐例复核和完整验证指标。 |
| [src/gridpath/verification/pathwise_study_v3/runtime.py](../src/gridpath/verification/pathwise_study_v3/runtime.py) | 两份pathwise网络分数、四种解码；不调用生成模型或修复模型。 |
| [src/gridpath/verification/pathwise_study_v3/training.py](../src/gridpath/verification/pathwise_study_v3/training.py) | 无tracker分支独立三遍训练；不续训其他验证方法的权重。 |
| [src/gridpath/verification/verify_levels/__init__.py](../src/gridpath/verification/verify_levels/__init__.py) | 包入口和方法／标签／选项注册。四等级状态跟踪对照；独立于既有实验的运行身份。 |
| [src/gridpath/verification/verify_levels/config.py](../src/gridpath/verification/verify_levels/config.py) | 状态提示配置的独立指纹；只读依赖baseline v3 G。 |
| [src/gridpath/verification/verify_levels/preparation.py](../src/gridpath/verification/verify_levels/preparation.py) | 纯CPU准备：原G来源、冻结数据、四档分词长度与共享预算。 |
| [src/gridpath/verification/verify_levels/reporting.py](../src/gridpath/verification/verify_levels/reporting.py) | 状态提示与基线的配对比较；所有指标读取独立产物，不使用旧改进结果。 |
| [src/gridpath/verification/verify_levels/representation.py](../src/gridpath/verification/verify_levels/representation.py) | 仅由网格和候选构造四档输入；不读取真值或合法前缀。 |
| [src/gridpath/verification/verify_levels/runtime.py](../src/gridpath/verification/verify_levels/runtime.py) | 在单进程作用域内复用既有训练/评价器；退出时恢复所有适配。 |
| [src/gridpath/verification/verify_multitask_calibrated/__init__.py](../src/gridpath/verification/verify_multitask_calibrated/__init__.py) | 包入口和方法／标签／选项注册。冻结T5/空间头，仅在开发集校准四个全局类别偏置。 |
| [src/gridpath/verification/verify_multitask_calibrated/calibration.py](../src/gridpath/verification/verify_multitask_calibrated/calibration.py) | 只接收开发记录的四维偏置校准；不会接收网格或执行器供判定。 |
| [src/gridpath/verification/verify_multitask_calibrated/cli.py](../src/gridpath/verification/verify_multitask_calibrated/cli.py) | 冻结多任务网络：开发集四偏置校准、零偏置消融及完整v3评价。 |
| [src/gridpath/verification/verify_multitask_calibrated/config.py](../src/gridpath/verification/verify_multitask_calibrated/config.py) | 独立校准身份；源网络、数据、已发表结果均保持只读。 |
| [src/gridpath/verification/verify_multitask_calibrated/model.py](../src/gridpath/verification/verify_multitask_calibrated/model.py) | 只平移模型已有logits，完整保留T5文本残差；不计算几何事实。 |
| [src/gridpath/verification/verify_multitask_calibrated/preparation.py](../src/gridpath/verification/verify_multitask_calibrated/preparation.py) | 只检查源权重/开发概率，不拟合真实偏置、不运行模型。 |
| [src/gridpath/verification/verify_multitask_calibrated/reporting.py](../src/gridpath/verification/verify_multitask_calibrated/reporting.py) | 配对比较同一G候选、执行器分支；同时呈现C140/G60联合诊断。 |
| [src/gridpath/verification/verify_multitask_calibrated/runtime.py](../src/gridpath/verification/verify_multitask_calibrated/runtime.py) | 作用域适配v3评分与台账；不改写基线源码。 |
| [src/gridpath/verification/verify_multitask_calibrated/verification.py](../src/gridpath/verification/verify_multitask_calibrated/verification.py) | 一次神经前向同时预测状态与诊断；没有执行器或坐标真值输入。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/__init__.py](../src/gridpath/verification/verify_multitask_pathwise_v3/__init__.py) | 包入口和方法／标签／选项注册。独立的路径诊断损失改进；复用原四偏置校准。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/calibration.py](../src/gridpath/verification/verify_multitask_pathwise_v3/calibration.py) | 仅用开发200记录拟合原四偏置；逐步argmax并返回最早模型错误。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/cli.py](../src/gridpath/verification/verify_multitask_pathwise_v3/cli.py) | tracker源网络的训练、开发概率、原四偏置校准与评价CLI；对外四组研究使用pathwise_study_v3入口。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/config.py](../src/gridpath/verification/verify_multitask_pathwise_v3/config.py) | 新实验的独立身份、目录和只读数据入口。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/objective.py](../src/gridpath/verification/verify_multitask_pathwise_v3/objective.py) | 二元结论平衡＋最难合法位置监督；不增加训练记录或输入事实。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/reporting.py](../src/gridpath/verification/verify_multitask_pathwise_v3/reporting.py) | tracker源网络的分面验证指标、源概率报告与CPU重放辅助。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/runtime.py](../src/gridpath/verification/verify_multitask_pathwise_v3/runtime.py) | 只评价原C140及原G60；无修复候选、无生成模型前向、无修复调用。 |
| [src/gridpath/verification/verify_multitask_pathwise_v3/training.py](../src/gridpath/verification/verify_multitask_pathwise_v3/training.py) | 独立原始初始化、V1000最多三遍；原有模型与运行目录只读。 |
| [src/gridpath/verification/verify_multitask_tracker/__init__.py](../src/gridpath/verification/verify_multitask_tracker/__init__.py) | 包入口和方法／标签／选项注册。可学习位移递推与空间辅助任务；独立于现有方法的实验身份。 |
| [src/gridpath/verification/verify_multitask_tracker/cli.py](../src/gridpath/verification/verify_multitask_tracker/cli.py) | 递推多任务验证：独立三遍训练、C140/G60诊断及四路线修复。 |
| [src/gridpath/verification/verify_multitask_tracker/config.py](../src/gridpath/verification/verify_multitask_tracker/config.py) | 独立原始初始化、固定三遍末权重；不修改既有训练身份。 |
| [src/gridpath/verification/verify_multitask_tracker/features.py](../src/gridpath/verification/verify_multitask_tracker/features.py) | 静态输入抄录与离线辅助标签严格分离；预测不计算执行轨迹。 |
| [src/gridpath/verification/verify_multitask_tracker/model.py](../src/gridpath/verification/verify_multitask_tracker/model.py) | 可学习动作位移递推；空间关系由神经头判断，无执行器/规则标签回填。 |
| [src/gridpath/verification/verify_multitask_tracker/objective.py](../src/gridpath/verification/verify_multitask_tracker/objective.py) | 同一条V记录内的诊断、状态和空间辅助监督，不增加训练记录或遍历。 |
| [src/gridpath/verification/verify_multitask_tracker/preparation.py](../src/gridpath/verification/verify_multitask_tracker/preparation.py) | CPU数据、来源、长度、预算审计；不初始化或运行预训练神经网络。 |
| [src/gridpath/verification/verify_multitask_tracker/reporting.py](../src/gridpath/verification/verify_multitask_tracker/reporting.py) | 配对比较同一G候选、执行器分支；同时呈现C140/G60联合诊断。 |
| [src/gridpath/verification/verify_multitask_tracker/runtime.py](../src/gridpath/verification/verify_multitask_tracker/runtime.py) | 作用域适配v3评分与台账；不改写基线源码。 |
| [src/gridpath/verification/verify_multitask_tracker/training.py](../src/gridpath/verification/verify_multitask_tracker/training.py) | 独立递推验证器训练；复用原子快照/暴露记账，不延长任何旧训练。 |
| [src/gridpath/verification/verify_multitask_tracker/verification.py](../src/gridpath/verification/verify_multitask_tracker/verification.py) | 一次神经前向同时预测状态与诊断；没有执行器或坐标真值输入。 |
| [src/gridpath/verification/verify_set/__init__.py](../src/gridpath/verification/verify_set/__init__.py) | 包入口和方法／标签／选项注册。第五种验证配置：固定关系文本与可学习障碍集合融合。 |
| [src/gridpath/verification/verify_set/config.py](../src/gridpath/verification/verify_set/config.py) | 独立训练身份；不修改或扩展现有四级来源指纹。 |
| [src/gridpath/verification/verify_set/model.py](../src/gridpath/verification/verify_set/model.py) | 关系辅助文本与可学习障碍集合融合：特征、集合注意力头及逐步验证网络。 |
| [src/gridpath/verification/verify_set/runtime.py](../src/gridpath/verification/verify_set/runtime.py) | 作用域适配通用训练器及v3评价器；所有替换在退出时恢复。 |
| [src/gridpath/verification/verify_set/study.py](../src/gridpath/verification/verify_set/study.py) | 五种配置的独立准备、CPU比较与可复现命令入口。 |
| [src/gridpath/verification/verify_v3/__init__.py](../src/gridpath/verification/verify_v3/__init__.py) | 包入口和方法／标签／选项注册。固定训练配方与末遍权重，执行G60+C140评价。 |
| [src/gridpath/verification/verify_v3/cli.py](../src/gridpath/verification/verify_v3/cli.py) | 统一v3入口：继承方法权重，独立C140/R80评价与配对比较。 |
| [src/gridpath/verification/verify_v3/config.py](../src/gridpath/verification/verify_v3/config.py) | 固定v3评价协议与三遍末源网络。 |
| [src/gridpath/verification/verify_v3/preparation.py](../src/gridpath/verification/verify_v3/preparation.py) | CPU检查v3数据、长度、训练来源与baseline v3 G；不运行神经模型。 |
| [src/gridpath/verification/verify_v3/reporting.py](../src/gridpath/verification/verify_v3/reporting.py) | 只在同一v3候选上比较，逐例保证共用G与执行器修复不变。 |
| [src/gridpath/verification/verify_v3/runtime.py](../src/gridpath/verification/verify_v3/runtime.py) | 作用域适配v3评分与台账；不改写基线源码。 |

</details>

<details>
<summary>scripts/（47个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [scripts/README.md](../scripts/README.md) | 公开运行入口和辅助脚本导航。 |
| [scripts/analysis/analyze_multitask_calibrated_v3.py](../scripts/analysis/analyze_multitask_calibrated_v3.py) | CPU审计冻结校准结果；只读已有预测，不运行网络或改动拟合参数。 |
| [scripts/analysis/analyze_multitask_study.py](../scripts/analysis/analyze_multitask_study.py) | CPU重放多任务2×2消融；只读已冻结预测，不运行模型或覆盖校准。 |
| [scripts/analysis/analyze_multitask_study_v3.py](../scripts/analysis/analyze_multitask_study_v3.py) | v3汇总目录的既有预测CPU审计；不运行神经模型。 |
| [scripts/analysis/analyze_multitask_tracker_v3.py](../scripts/analysis/analyze_multitask_tracker_v3.py) | CPU复核递推多任务保存结果；不运行模型、不更改训练/评价产物。 |
| [scripts/analysis/analyze_repair_candidaterank_backends.py](../scripts/analysis/analyze_repair_candidaterank_backends.py) | 仅CPU：复核候选排序结果并比较两种冻结验证后端，不加载模型。 |
| [scripts/analysis/analyze_repair_first_action.py](../scripts/analysis/analyze_repair_first_action.py) | 只重放已有路径、统计配对收益；不加载模型、不接触参考实现作者目录。 |
| [scripts/analysis/analyze_repair_iterative_after_multitask_pathwise_v3.py](../scripts/analysis/analyze_repair_iterative_after_multitask_pathwise_v3.py) | 仅CPU：重放有限轮修复，独立重算路径，核对候选预算与逐轮增损。 |
| [scripts/analysis/analyze_verify_5level_v3.py](../scripts/analysis/analyze_verify_5level_v3.py) | 五配置结果CPU审计；不加载神经模型、不改训练或推理绑定。 |
| [scripts/audit_release.py](../scripts/audit_release.py) | 只读检查发布文件清单、隐私模式、Markdown链接与压缩证据哈希。 |
| [scripts/baseline_v3.py](../scripts/baseline_v3.py) | 基线命令调度层；生成资源、准备、训练、评价和测试的实际命令。 |
| [scripts/create_run.py](../scripts/create_run.py) | 建立仓库外的独立复现目录，复制代码与固定数据，不复制发表结果、权重或校准锁。 |
| [scripts/internal/multitask_improvement.py](../scripts/internal/multitask_improvement.py) | 多任务验证的共享调度后端的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/multitask_improvement_v3.py](../scripts/internal/multitask_improvement_v3.py) | 多任务验证主线与2×2消融的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/pathwise_improvement_v3.py](../scripts/internal/pathwise_improvement_v3.py) | 独立pathwise验证及2×2消融的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/phase4_v3.py](../scripts/internal/phase4_v3.py) | 四模型基线内部流程的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/repair_candidaterank_after_multitask_v3.py](../scripts/internal/repair_candidaterank_after_multitask_v3.py) | multitask后的三候选修复的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/repair_candidaterank_after_relationset_v3.py](../scripts/internal/repair_candidaterank_after_relationset_v3.py) | relation_set后的三候选修复的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/repair_first_action_v3.py](../scripts/internal/repair_first_action_v3.py) | 单候选首步禁向修复的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/repair_iterative_after_multitask_pathwise_v3.py](../scripts/internal/repair_iterative_after_multitask_pathwise_v3.py) | pathwise后的single3／single6／iterative3修复的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/run_multitask_improvement.sh](../scripts/internal/run_multitask_improvement.sh) | 多任务验证的共享调度后端的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/run_phase4_v3.sh](../scripts/internal/run_phase4_v3.sh) | 四模型基线内部流程的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/run_verify_4level_v3.sh](../scripts/internal/run_verify_4level_v3.sh) | 五等级中的前四种配置的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/run_verify_multitask_calibrated_v3.sh](../scripts/internal/run_verify_multitask_calibrated_v3.sh) | 冻结tracker的四偏置校准后端的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/run_verify_multitask_pathwise_v3.sh](../scripts/internal/run_verify_multitask_pathwise_v3.sh) | pathwise的tracker源网络的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/run_verify_multitask_tracker_v3.sh](../scripts/internal/run_verify_multitask_tracker_v3.sh) | tracker验证源网络的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/run_verify_multitask_v3.sh](../scripts/internal/run_verify_multitask_v3.sh) | 无tracker坐标辅助验证后端的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/internal/verify_4level_v3.py](../scripts/internal/verify_4level_v3.py) | 五等级中的前四种配置的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/verify_5level_v3.py](../scripts/internal/verify_5level_v3.py) | 五等级状态提示验证的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/verify_multitask_calibrated_v3.py](../scripts/internal/verify_multitask_calibrated_v3.py) | 冻结tracker的四偏置校准后端的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/verify_multitask_pathwise_v3.py](../scripts/internal/verify_multitask_pathwise_v3.py) | pathwise的tracker源网络的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/verify_multitask_tracker_v3.py](../scripts/internal/verify_multitask_tracker_v3.py) | tracker验证源网络的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/internal/verify_multitask_v3.py](../scripts/internal/verify_multitask_v3.py) | 无tracker坐标辅助验证后端的Python入口，设置离线模型模式并调用对应CLI。 |
| [scripts/resources/check_phase2.py](../scripts/resources/check_phase2.py) | 执行有固定上限的阶段 2 CPU 检查，不构造正式数据、不训练或下载。 |
| [scripts/resources/fetch_pinned_models.py](../scripts/resources/fetch_pinned_models.py) | 按已发布清单下载固定模型，保留清单原文，避免下载时间等字段改变实验绑定。 |
| [scripts/resources/inspect_upstream.py](../scripts/resources/inspect_upstream.py) | 有限检查官方单目标函数；不导入或运行上游脚本的批处理入口。 |
| [scripts/resources/prepare_models.py](../scripts/resources/prepare_models.py) | 固定清单的断点下载和文件校验工具；公开入口为fetch_pinned_models.py。 |
| [scripts/review_published_results.py](../scripts/review_published_results.py) | 不加载权重，以CPU重放公开预测、路径评分、验证指标和有限轮修复过程。 |
| [scripts/run_baseline_v3.sh](../scripts/run_baseline_v3.sh) | 四模型基线的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_multitask_improvement_v3.sh](../scripts/run_multitask_improvement_v3.sh) | 多任务验证主线与2×2消融的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_pathwise_improvement_v3.sh](../scripts/run_pathwise_improvement_v3.sh) | 独立pathwise验证及2×2消融的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_repair_candidaterank_after_multitask_v3.sh](../scripts/run_repair_candidaterank_after_multitask_v3.sh) | multitask后的三候选修复的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_repair_candidaterank_after_relationset_v3.sh](../scripts/run_repair_candidaterank_after_relationset_v3.sh) | relation_set后的三候选修复的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_repair_first_action_v3.sh](../scripts/run_repair_first_action_v3.sh) | 单候选首步禁向修复的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_repair_iterative_after_multitask_pathwise_v3.sh](../scripts/run_repair_iterative_after_multitask_pathwise_v3.sh) | pathwise后的single3／single6／iterative3修复的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/run_verify_5level_v3.sh](../scripts/run_verify_5level_v3.sh) | 五等级状态提示验证的Shell入口；定位项目根目录、调用可配置Conda环境并保存日志。 |
| [scripts/tools/close_interrupted_run.py](../scripts/tools/close_interrupted_run.py) | 旧 GPU 进程确认停止后，为未正常结束的会话保守结账。 |

</details>

<details>
<summary>tests/（22个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [tests/README.md](../tests/README.md) | CPU检查分组与运行方式。 |
| [tests/core/test_bfs.py](../tests/core/test_bfs.py) | 验证独立 BFS 的最短距离、稳定路径和边界情形。 |
| [tests/core/test_corruptions.py](../tests/core/test_corruptions.py) | 检查原索引编辑、候选去重和双错误的反事实审计条件。 |
| [tests/core/test_data_schema.py](../tests/core/test_data_schema.py) | 验证环境标识、布局隔离、网格回读和任务输入的信息边界。 |
| [tests/core/test_executor.py](../tests/core/test_executor.py) | 覆盖失败位置、终点后缀和结构化轨迹的语义边界。 |
| [tests/core/test_metrics.py](../tests/core/test_metrics.py) | 使用简短可执行示例验证评估分母、漏检及格式错误处理。 |
| [tests/core/test_types.py](../tests/core/test_types.py) | 网格输入校验和官方矩阵表示的边界检查。 |
| [tests/integration/test_baseline_v3_entry.py](../tests/integration/test_baseline_v3_entry.py) | 仅CPU检查命令计划，不下载、不训练、不运行神经模型。 |
| [tests/integration/test_current_release.py](../tests/integration/test_current_release.py) | 当前公开版只依赖v3；迁移不改变固定数据与预算。 |
| [tests/integration/test_layout.py](../tests/integration/test_layout.py) | 物理分组、稳定导入与来源路径的CPU回归。 |
| [tests/repair/test_repair_candidaterank_after_multitask.py](../tests/repair/test_repair_candidaterank_after_multitask.py) | 三候选流程、神经选择隔离、原路径保护与同预算消融的CPU回归。 |
| [tests/repair/test_repair_first_action_constraints.py](../tests/repair/test_repair_first_action_constraints.py) | CPU动作token语法与禁向回调检查；不下载模型。 |
| [tests/repair/test_repair_first_action_experiment.py](../tests/repair/test_repair_first_action_experiment.py) | 修复评价接口回归：固定反馈、单调用、完整分母、序列化与消融比较。 |
| [tests/repair/test_repair_first_action_policy.py](../tests/repair/test_repair_first_action_policy.py) | 用合成预测测试前缀修复、首步禁向、有效路径保护和无执行器决策。 |
| [tests/repair/test_repair_iterative_pathwise_experiment_v3.py](../tests/repair/test_repair_iterative_pathwise_experiment_v3.py) | pathwise后修复：三配置、七类CSV、最终选择及第一轮精确重放。 |
| [tests/repair/test_repair_iterative_pathwise_source_v3.py](../tests/repair/test_repair_iterative_pathwise_source_v3.py) | pathwise来源隔离、候选校准一致性与冻结输入身份。 |
| [tests/repair/test_repair_iterative_policy_v3.py](../tests/repair/test_repair_iterative_policy_v3.py) | CPU有限轮策略、工作／保留路径分离及严格六候选预算检查。 |
| [tests/repair/test_repair_iterative_predictor_v3.py](../tests/repair/test_repair_iterative_predictor_v3.py) | CPU三／六beam解码、请求身份、预算和缓存隔离检查。 |
| [tests/verification/test_pathwise_study_v3.py](../tests/verification/test_pathwise_study_v3.py) | 独立pathwise的2×2消融：同损失、输入边界、来源和开发隔离。 |
| [tests/verification/test_step_verifier.py](../tests/verification/test_step_verifier.py) | 结构化组件的小型CPU回归；不加载真实权重、不启动正式训练。 |
| [tests/verification/test_verify_5level_v3.py](../tests/verification/test_verify_5level_v3.py) | 集合融合的输入边界、梯度、检查点恢复和完整v3 CPU重放。 |
| [tests/verification/test_verify_multitask_pathwise_v3.py](../tests/verification/test_verify_multitask_pathwise_v3.py) | 路径级验证的CPU检查：目标、首错屏蔽、开发隔离及只读对照。 |

</details>

<details>
<summary>manifests/（11个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [manifests/README.md](../manifests/README.md) | 可复现性清单及来源核验边界说明。 |
| [manifests/data_audit_v3.json](../manifests/data_audit_v3.json) | 4000／200样本计数、布局隔离、错误配额与单／双事件审计结果。 |
| [manifests/data_construction_v3.json](../manifests/data_construction_v3.json) | CPU数据构造耗时与零GPU调用记录。 |
| [manifests/data_publication.json](../manifests/data_publication.json) | 公开构造器重建数据的完整性说明及历史指纹边界。 |
| [manifests/dataset_v3.json](../manifests/dataset_v3.json) | 冻结数据路径、条数、文件SHA256、构造来源、配额与配对规则。 |
| [manifests/flan_models.json](../manifests/flan_models.json) | Flan-T5-small/base的固定revision、模型文件大小与哈希。 |
| [manifests/models.json](../manifests/models.json) | 原始T5-small/base的固定revision、模型文件大小与哈希。 |
| [manifests/phase2_checks.json](../manifests/phase2_checks.json) | 执行器、BFS及上游一致性短检查的已保存结果。 |
| [manifests/public_repository.json](../manifests/public_repository.json) | 公开范围、发布检查结果及逐文件大小／SHA256清单；清单不自包含自身哈希。 |
| [manifests/result_archives.json](../manifests/result_archives.json) | 全部压缩逐例证据的相对路径、记录数与SHA256。 |
| [manifests/upstream_probe.json](../manifests/upstream_probe.json) | 固定上游执行函数的位置、commit、源码哈希与审阅结果。 |

</details>

<details>
<summary>results/公共文件（3个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/README.md](../results/README.md) | 当前结果目录、证据格式与方法索引说明。 |
| [results/release_checks.json](../results/release_checks.json) | 当前公开版的软件、逐例证据、数据重建与入口检查摘要。 |
| [results/training_summary.json](../results/training_summary.json) | 当前方法所用训练组件的更新／暴露／耗时及真实历史GPU累计摘要。 |

</details>

<details>
<summary>results/improvement_repair_candidaterank_after_multitask_v3/（27个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_repair_candidaterank_after_multitask_v3/by_error_dev.csv](../results/improvement_repair_candidaterank_after_multitask_v3/by_error_dev.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/by_error_test_id.csv](../results/improvement_repair_candidaterank_after_multitask_v3/by_error_test_id.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/by_error_test_ood.csv](../results/improvement_repair_candidaterank_after_multitask_v3/by_error_test_ood.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/candidate_verification_dev.csv](../results/improvement_repair_candidaterank_after_multitask_v3/candidate_verification_dev.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/candidate_verification_test_id.csv](../results/improvement_repair_candidaterank_after_multitask_v3/candidate_verification_test_id.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/candidate_verification_test_ood.csv](../results/improvement_repair_candidaterank_after_multitask_v3/candidate_verification_test_ood.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/metrics_dev.csv](../results/improvement_repair_candidaterank_after_multitask_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/metrics_test_id.csv](../results/improvement_repair_candidaterank_after_multitask_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/metrics_test_ood.csv](../results/improvement_repair_candidaterank_after_multitask_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/pool_diagnostics_dev.csv](../results/improvement_repair_candidaterank_after_multitask_v3/pool_diagnostics_dev.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/pool_diagnostics_test_id.csv](../results/improvement_repair_candidaterank_after_multitask_v3/pool_diagnostics_test_id.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/pool_diagnostics_test_ood.csv](../results/improvement_repair_candidaterank_after_multitask_v3/pool_diagnostics_test_ood.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/summary_dev.json](../results/improvement_repair_candidaterank_after_multitask_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/summary_test_id.json](../results/improvement_repair_candidaterank_after_multitask_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/summary_test_ood.json](../results/improvement_repair_candidaterank_after_multitask_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/dev/review.json](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/dev/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/dev/summary.json](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_id/review.json](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_id/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_id/summary.json](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_ood/review.json](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_ood/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_ood/summary.json](../results/improvement_repair_candidaterank_after_multitask_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/verification_dev.csv](../results/improvement_repair_candidaterank_after_multitask_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/verification_test_id.csv](../results/improvement_repair_candidaterank_after_multitask_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_candidaterank_after_multitask_v3/verification_test_ood.csv](../results/improvement_repair_candidaterank_after_multitask_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_repair_candidaterank_after_relationset_v3/（28个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_repair_candidaterank_after_relationset_v3/backend_comparison.json](../results/improvement_repair_candidaterank_after_relationset_v3/backend_comparison.json) | multitask与relation_set后修复结果的配对比较。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/by_error_dev.csv](../results/improvement_repair_candidaterank_after_relationset_v3/by_error_dev.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/by_error_test_id.csv](../results/improvement_repair_candidaterank_after_relationset_v3/by_error_test_id.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/by_error_test_ood.csv](../results/improvement_repair_candidaterank_after_relationset_v3/by_error_test_ood.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/candidate_verification_dev.csv](../results/improvement_repair_candidaterank_after_relationset_v3/candidate_verification_dev.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/candidate_verification_test_id.csv](../results/improvement_repair_candidaterank_after_relationset_v3/candidate_verification_test_id.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/candidate_verification_test_ood.csv](../results/improvement_repair_candidaterank_after_relationset_v3/candidate_verification_test_ood.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/metrics_dev.csv](../results/improvement_repair_candidaterank_after_relationset_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/metrics_test_id.csv](../results/improvement_repair_candidaterank_after_relationset_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/metrics_test_ood.csv](../results/improvement_repair_candidaterank_after_relationset_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/pool_diagnostics_dev.csv](../results/improvement_repair_candidaterank_after_relationset_v3/pool_diagnostics_dev.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/pool_diagnostics_test_id.csv](../results/improvement_repair_candidaterank_after_relationset_v3/pool_diagnostics_test_id.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/pool_diagnostics_test_ood.csv](../results/improvement_repair_candidaterank_after_relationset_v3/pool_diagnostics_test_ood.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/summary_dev.json](../results/improvement_repair_candidaterank_after_relationset_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/summary_test_id.json](../results/improvement_repair_candidaterank_after_relationset_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/summary_test_ood.json](../results/improvement_repair_candidaterank_after_relationset_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/dev/review.json](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/dev/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/dev/summary.json](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/review.json](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/summary.json](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_ood/review.json](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_ood/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_ood/summary.json](../results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/verification_dev.csv](../results/improvement_repair_candidaterank_after_relationset_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/verification_test_id.csv](../results/improvement_repair_candidaterank_after_relationset_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_candidaterank_after_relationset_v3/verification_test_ood.csv](../results/improvement_repair_candidaterank_after_relationset_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_repair_first_action_v3/（19个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_repair_first_action_v3/metrics_dev.csv](../results/improvement_repair_first_action_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_first_action_v3/metrics_test_id.csv](../results/improvement_repair_first_action_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_first_action_v3/metrics_test_ood.csv](../results/improvement_repair_first_action_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_first_action_v3/summary_dev.json](../results/improvement_repair_first_action_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_first_action_v3/summary_test_id.json](../results/improvement_repair_first_action_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_first_action_v3/summary_test_ood.json](../results/improvement_repair_first_action_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_first_action_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_repair_first_action_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_first_action_v3/t5_base/dev/review.json](../results/improvement_repair_first_action_v3/t5_base/dev/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_first_action_v3/t5_base/dev/summary.json](../results/improvement_repair_first_action_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_first_action_v3/t5_base/development_lock.json](../results/improvement_repair_first_action_v3/t5_base/development_lock.json) | 开发身份、使用配置或选项集合的冻结证据。 |
| [results/improvement_repair_first_action_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_repair_first_action_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_first_action_v3/t5_base/test_id/review.json](../results/improvement_repair_first_action_v3/t5_base/test_id/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_first_action_v3/t5_base/test_id/summary.json](../results/improvement_repair_first_action_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_first_action_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_repair_first_action_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_first_action_v3/t5_base/test_ood/review.json](../results/improvement_repair_first_action_v3/t5_base/test_ood/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_first_action_v3/t5_base/test_ood/summary.json](../results/improvement_repair_first_action_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_first_action_v3/verification_dev.csv](../results/improvement_repair_first_action_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_first_action_v3/verification_test_id.csv](../results/improvement_repair_first_action_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_first_action_v3/verification_test_ood.csv](../results/improvement_repair_first_action_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_repair_iterative_after_multitask_pathwise_v3/（52个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/by_error_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/by_error_dev.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/by_error_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/by_error_test_id.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/by_error_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/by_error_test_ood.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/candidate_verification_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/candidate_verification_dev.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/candidate_verification_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/candidate_verification_test_id.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/candidate_verification_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/candidate_verification_test_ood.csv) | 新修复候选的验证诊断与误判统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/costs_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/costs_dev.csv) | 实际前向、缓存、调用位、耗时及可用的内存成本统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/costs_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/costs_test_id.csv) | 实际前向、缓存、调用位、耗时及可用的内存成本统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/costs_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/costs_test_ood.csv) | 实际前向、缓存、调用位、耗时及可用的内存成本统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/metrics_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/metrics_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/metrics_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/pool_diagnostics_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/pool_diagnostics_dev.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/pool_diagnostics_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/pool_diagnostics_test_id.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/pool_diagnostics_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/pool_diagnostics_test_ood.csv) | 候选数量、去重、真实成功覆盖、选择漏失及其离线诊断。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/rounds_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/rounds_dev.csv) | 每轮修复的输入、调用、停止、成功变化及增损统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/rounds_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/rounds_test_id.csv) | 每轮修复的输入、调用、停止、成功变化及增损统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/rounds_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/rounds_test_ood.csv) | 每轮修复的输入、调用、停止、成功变化及增损统计。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/summary_dev.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/summary_test_id.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/summary_test_ood.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/analysis.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/analysis.json) | 保存预测的CPU汇总分析和配对诊断。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/iterative3/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/iterative3/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/iterative3/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/iterative3/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/iterative3/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/iterative3/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single3/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single3/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single3/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single3/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single3/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single3/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single6/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single6/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single6/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single6/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single6/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/dev/single6/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/iterative3/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/iterative3/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/iterative3/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/iterative3/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/iterative3/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/iterative3/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single3/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single3/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single3/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single3/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single3/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single3/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single6/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single6/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single6/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single6/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single6/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_id/single6/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/iterative3/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/iterative3/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/iterative3/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/iterative3/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/iterative3/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/iterative3/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single3/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single3/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single3/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single3/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single3/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single3/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single6/cases.jsonl.gz](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single6/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single6/review.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single6/review.json) | 单组结果的CPU重放与协议完整性复核。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single6/summary.json](../results/improvement_repair_iterative_after_multitask_pathwise_v3/t5_base/test_ood/single6/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/verification_dev.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/verification_test_id.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_repair_iterative_after_multitask_pathwise_v3/verification_test_ood.csv](../results/improvement_repair_iterative_after_multitask_pathwise_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_5level_v3/（9个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_5level_v3/comparison_dev.json](../results/improvement_verify_5level_v3/comparison_dev.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_5level_v3/comparison_metrics_dev.csv](../results/improvement_verify_5level_v3/comparison_metrics_dev.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_5level_v3/comparison_metrics_test_id.csv](../results/improvement_verify_5level_v3/comparison_metrics_test_id.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_5level_v3/comparison_metrics_test_ood.csv](../results/improvement_verify_5level_v3/comparison_metrics_test_ood.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_5level_v3/comparison_test_id.json](../results/improvement_verify_5level_v3/comparison_test_id.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_5level_v3/comparison_test_ood.json](../results/improvement_verify_5level_v3/comparison_test_ood.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_5level_v3/comparison_verification_dev.csv](../results/improvement_verify_5level_v3/comparison_verification_dev.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_5level_v3/comparison_verification_test_id.csv](../results/improvement_verify_5level_v3/comparison_verification_test_id.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_5level_v3/comparison_verification_test_ood.csv](../results/improvement_verify_5level_v3/comparison_verification_test_ood.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |

</details>

<details>
<summary>results/improvement_verify_format_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_format_v3/metrics_dev.csv](../results/improvement_verify_format_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_format_v3/metrics_test_id.csv](../results/improvement_verify_format_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_format_v3/metrics_test_ood.csv](../results/improvement_verify_format_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_format_v3/review_dev.json](../results/improvement_verify_format_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_format_v3/review_test_id.json](../results/improvement_verify_format_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_format_v3/review_test_ood.json](../results/improvement_verify_format_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_format_v3/summary_dev.json](../results/improvement_verify_format_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_format_v3/summary_test_id.json](../results/improvement_verify_format_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_format_v3/summary_test_ood.json](../results/improvement_verify_format_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_format_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_format_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_format_v3/t5_base/dev/summary.json](../results/improvement_verify_format_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_format_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_format_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_format_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_format_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_format_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_format_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_format_v3/t5_base/test_id/summary.json](../results/improvement_verify_format_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_format_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_format_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_format_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_format_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_format_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_format_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_format_v3/t5_base/test_ood/summary.json](../results/improvement_verify_format_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_format_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_format_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_format_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_format_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_format_v3/verification_dev.csv](../results/improvement_verify_format_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_format_v3/verification_test_id.csv](../results/improvement_verify_format_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_format_v3/verification_test_ood.csv](../results/improvement_verify_format_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_calibrated_v3/（36个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_calibrated_v3/comparison_coordinates_dev.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_coordinates_dev.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_coordinates_test_id.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_coordinates_test_id.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_coordinates_test_ood.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_coordinates_test_ood.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_dev.json](../results/improvement_verify_multitask_calibrated_v3/comparison_dev.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_metrics_dev.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_metrics_dev.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_metrics_test_id.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_metrics_test_id.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_metrics_test_ood.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_metrics_test_ood.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_test_id.json](../results/improvement_verify_multitask_calibrated_v3/comparison_test_id.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_test_ood.json](../results/improvement_verify_multitask_calibrated_v3/comparison_test_ood.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_verification_dev.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_verification_dev.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_verification_test_id.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_verification_test_id.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_calibrated_v3/comparison_verification_test_ood.csv](../results/improvement_verify_multitask_calibrated_v3/comparison_verification_test_ood.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_calibrated_v3/metrics_dev.csv](../results/improvement_verify_multitask_calibrated_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_calibrated_v3/metrics_test_id.csv](../results/improvement_verify_multitask_calibrated_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_calibrated_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_calibrated_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_calibrated_v3/review_dev.json](../results/improvement_verify_multitask_calibrated_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_calibrated_v3/review_test_id.json](../results/improvement_verify_multitask_calibrated_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_calibrated_v3/review_test_ood.json](../results/improvement_verify_multitask_calibrated_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_calibrated_v3/summary_dev.json](../results/improvement_verify_multitask_calibrated_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_calibrated_v3/summary_test_id.json](../results/improvement_verify_multitask_calibrated_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_calibrated_v3/summary_test_ood.json](../results/improvement_verify_multitask_calibrated_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_calibrated_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_calibrated_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_calibrated_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_calibrated_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_calibrated_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_calibrated_v3/verification_dev.csv](../results/improvement_verify_multitask_calibrated_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_calibrated_v3/verification_test_id.csv](../results/improvement_verify_multitask_calibrated_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_calibrated_v3/verification_test_ood.csv](../results/improvement_verify_multitask_calibrated_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_no_aux_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_no_aux_v3/metrics_dev.csv](../results/improvement_verify_multitask_no_aux_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_aux_v3/metrics_test_id.csv](../results/improvement_verify_multitask_no_aux_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_aux_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_no_aux_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_aux_v3/review_dev.json](../results/improvement_verify_multitask_no_aux_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_aux_v3/review_test_id.json](../results/improvement_verify_multitask_no_aux_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_aux_v3/review_test_ood.json](../results/improvement_verify_multitask_no_aux_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_aux_v3/summary_dev.json](../results/improvement_verify_multitask_no_aux_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_aux_v3/summary_test_id.json](../results/improvement_verify_multitask_no_aux_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_aux_v3/summary_test_ood.json](../results/improvement_verify_multitask_no_aux_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_no_aux_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_no_aux_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_no_aux_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_aux_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_aux_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_aux_v3/verification_dev.csv](../results/improvement_verify_multitask_no_aux_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_no_aux_v3/verification_test_id.csv](../results/improvement_verify_multitask_no_aux_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_no_aux_v3/verification_test_ood.csv](../results/improvement_verify_multitask_no_aux_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_no_tracker_calibrated_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/metrics_dev.csv](../results/improvement_verify_multitask_no_tracker_calibrated_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/metrics_test_id.csv](../results/improvement_verify_multitask_no_tracker_calibrated_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_no_tracker_calibrated_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/review_dev.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/review_test_id.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/review_test_ood.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/summary_dev.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/summary_test_id.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/summary_test_ood.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_calibrated_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/verification_dev.csv](../results/improvement_verify_multitask_no_tracker_calibrated_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/verification_test_id.csv](../results/improvement_verify_multitask_no_tracker_calibrated_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_no_tracker_calibrated_v3/verification_test_ood.csv](../results/improvement_verify_multitask_no_tracker_calibrated_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_no_tracker_v3/（36个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_coordinates_dev.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_coordinates_dev.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_coordinates_test_id.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_coordinates_test_id.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_coordinates_test_ood.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_coordinates_test_ood.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_dev.json](../results/improvement_verify_multitask_no_tracker_v3/comparison_dev.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_metrics_dev.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_metrics_dev.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_metrics_test_id.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_metrics_test_id.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_metrics_test_ood.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_metrics_test_ood.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_test_id.json](../results/improvement_verify_multitask_no_tracker_v3/comparison_test_id.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_test_ood.json](../results/improvement_verify_multitask_no_tracker_v3/comparison_test_ood.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_verification_dev.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_verification_dev.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_verification_test_id.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_verification_test_id.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/comparison_verification_test_ood.csv](../results/improvement_verify_multitask_no_tracker_v3/comparison_verification_test_ood.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_no_tracker_v3/metrics_dev.csv](../results/improvement_verify_multitask_no_tracker_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_tracker_v3/metrics_test_id.csv](../results/improvement_verify_multitask_no_tracker_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_tracker_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_no_tracker_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_no_tracker_v3/review_dev.json](../results/improvement_verify_multitask_no_tracker_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_tracker_v3/review_test_id.json](../results/improvement_verify_multitask_no_tracker_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_tracker_v3/review_test_ood.json](../results/improvement_verify_multitask_no_tracker_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_no_tracker_v3/summary_dev.json](../results/improvement_verify_multitask_no_tracker_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_tracker_v3/summary_test_id.json](../results/improvement_verify_multitask_no_tracker_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_tracker_v3/summary_test_ood.json](../results/improvement_verify_multitask_no_tracker_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_no_tracker_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_no_tracker_v3/verification_dev.csv](../results/improvement_verify_multitask_no_tracker_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_no_tracker_v3/verification_test_id.csv](../results/improvement_verify_multitask_no_tracker_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_no_tracker_v3/verification_test_ood.csv](../results/improvement_verify_multitask_no_tracker_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_pathwise_v3/（51个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_pathwise_v3/analysis_completed.json](../results/improvement_verify_multitask_pathwise_v3/analysis_completed.json) | 完整实验运行后的CPU复核、指标重算与来源检查。 |
| [results/improvement_verify_multitask_pathwise_v3/by_error_dev.csv](../results/improvement_verify_multitask_pathwise_v3/by_error_dev.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_verify_multitask_pathwise_v3/by_error_test_id.csv](../results/improvement_verify_multitask_pathwise_v3/by_error_test_id.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_verify_multitask_pathwise_v3/by_error_test_ood.csv](../results/improvement_verify_multitask_pathwise_v3/by_error_test_ood.csv) | 按原始错误类别细分的修复指标，保留每组分母。 |
| [results/improvement_verify_multitask_pathwise_v3/calibration/t5_base/no_tracker.json](../results/improvement_verify_multitask_pathwise_v3/calibration/t5_base/no_tracker.json) | 对应网络的开发集四偏置、拟合目标、来源及适用的五折留出诊断；属于公开证据，不自动复制为新运行校准。 |
| [results/improvement_verify_multitask_pathwise_v3/calibration/t5_base/tracker.json](../results/improvement_verify_multitask_pathwise_v3/calibration/t5_base/tracker.json) | 对应网络的开发集四偏置、拟合目标、来源及适用的五折留出诊断；属于公开证据，不自动复制为新运行校准。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/dev/summary.json](../results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_id/summary.json](../results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_pathwise_v3/raw/balanced/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/dev/summary.json](../results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_id/summary.json](../results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_pathwise_v3/raw/no_tracker/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/review_dev.json](../results/improvement_verify_multitask_pathwise_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_pathwise_v3/review_test_id.json](../results/improvement_verify_multitask_pathwise_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_pathwise_v3/review_test_ood.json](../results/improvement_verify_multitask_pathwise_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_pathwise_v3/summary_dev.json](../results/improvement_verify_multitask_pathwise_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_pathwise_v3/summary_test_id.json](../results/improvement_verify_multitask_pathwise_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_pathwise_v3/summary_test_ood.json](../results/improvement_verify_multitask_pathwise_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/main/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/main/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/main/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/main/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_calibration/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_calibration/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_calibration/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_calibration/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker_no_calibration/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker_no_calibration/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker_no_calibration/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/dev/no_tracker_no_calibration/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/main/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/main/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/main/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/main/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_calibration/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_calibration/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_calibration/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_calibration/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker_no_calibration/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker_no_calibration/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker_no_calibration/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_id/no_tracker_no_calibration/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/main/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/main/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/main/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/main/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_calibration/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_calibration/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_calibration/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_calibration/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker_no_calibration/cases.jsonl.gz](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker_no_calibration/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker_no_calibration/summary.json](../results/improvement_verify_multitask_pathwise_v3/t5_base/test_ood/no_tracker_no_calibration/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_pathwise_v3/verification_dev.csv](../results/improvement_verify_multitask_pathwise_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_pathwise_v3/verification_test_id.csv](../results/improvement_verify_multitask_pathwise_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_pathwise_v3/verification_test_ood.csv](../results/improvement_verify_multitask_pathwise_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_tracker_no_coordinate_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/metrics_dev.csv](../results/improvement_verify_multitask_tracker_no_coordinate_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/metrics_test_id.csv](../results/improvement_verify_multitask_tracker_no_coordinate_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_tracker_no_coordinate_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/review_dev.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/review_test_id.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/review_test_ood.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/summary_dev.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/summary_test_id.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/summary_test_ood.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_tracker_no_coordinate_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/verification_dev.csv](../results/improvement_verify_multitask_tracker_no_coordinate_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/verification_test_id.csv](../results/improvement_verify_multitask_tracker_no_coordinate_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_tracker_no_coordinate_v3/verification_test_ood.csv](../results/improvement_verify_multitask_tracker_no_coordinate_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_tracker_v3/（36个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_tracker_v3/comparison_coordinates_dev.csv](../results/improvement_verify_multitask_tracker_v3/comparison_coordinates_dev.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_coordinates_test_id.csv](../results/improvement_verify_multitask_tracker_v3/comparison_coordinates_test_id.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_coordinates_test_ood.csv](../results/improvement_verify_multitask_tracker_v3/comparison_coordinates_test_ood.csv) | 同一候选上不同网络的辅助坐标指标对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_dev.json](../results/improvement_verify_multitask_tracker_v3/comparison_dev.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_metrics_dev.csv](../results/improvement_verify_multitask_tracker_v3/comparison_metrics_dev.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_metrics_test_id.csv](../results/improvement_verify_multitask_tracker_v3/comparison_metrics_test_id.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_metrics_test_ood.csv](../results/improvement_verify_multitask_tracker_v3/comparison_metrics_test_ood.csv) | 同一候选上不同验证配置的路径与修复指标对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_test_id.json](../results/improvement_verify_multitask_tracker_v3/comparison_test_id.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_test_ood.json](../results/improvement_verify_multitask_tracker_v3/comparison_test_ood.json) | 该分区同数据、同生成器的配置比较，含配对一致性检查与分项结果。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_verification_dev.csv](../results/improvement_verify_multitask_tracker_v3/comparison_verification_dev.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_verification_test_id.csv](../results/improvement_verify_multitask_tracker_v3/comparison_verification_test_id.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_tracker_v3/comparison_verification_test_ood.csv](../results/improvement_verify_multitask_tracker_v3/comparison_verification_test_ood.csv) | 同一候选上不同验证配置的分类与首错诊断对比。 |
| [results/improvement_verify_multitask_tracker_v3/metrics_dev.csv](../results/improvement_verify_multitask_tracker_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_tracker_v3/metrics_test_id.csv](../results/improvement_verify_multitask_tracker_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_tracker_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_tracker_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_tracker_v3/review_dev.json](../results/improvement_verify_multitask_tracker_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_tracker_v3/review_test_id.json](../results/improvement_verify_multitask_tracker_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_tracker_v3/review_test_ood.json](../results/improvement_verify_multitask_tracker_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_tracker_v3/summary_dev.json](../results/improvement_verify_multitask_tracker_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_tracker_v3/summary_test_id.json](../results/improvement_verify_multitask_tracker_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_tracker_v3/summary_test_ood.json](../results/improvement_verify_multitask_tracker_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_tracker_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_tracker_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_tracker_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_tracker_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_tracker_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_tracker_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_tracker_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_tracker_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_tracker_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_tracker_v3/verification_dev.csv](../results/improvement_verify_multitask_tracker_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_tracker_v3/verification_test_id.csv](../results/improvement_verify_multitask_tracker_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_tracker_v3/verification_test_ood.csv](../results/improvement_verify_multitask_tracker_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_v3/（14个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_v3/coordinates_dev.csv](../results/improvement_verify_multitask_v3/coordinates_dev.csv) | 神经坐标／辅助状态预测的离线准确率及分组。 |
| [results/improvement_verify_multitask_v3/coordinates_test_id.csv](../results/improvement_verify_multitask_v3/coordinates_test_id.csv) | 神经坐标／辅助状态预测的离线准确率及分组。 |
| [results/improvement_verify_multitask_v3/coordinates_test_ood.csv](../results/improvement_verify_multitask_v3/coordinates_test_ood.csv) | 神经坐标／辅助状态预测的离线准确率及分组。 |
| [results/improvement_verify_multitask_v3/index.json](../results/improvement_verify_multitask_v3/index.json) | 统一研究选项到源网络／后端结果目录的导航映射。 |
| [results/improvement_verify_multitask_v3/metrics_dev.csv](../results/improvement_verify_multitask_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_v3/metrics_test_id.csv](../results/improvement_verify_multitask_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_v3/namespace_checks.json](../results/improvement_verify_multitask_v3/namespace_checks.json) | 公开方法命名、后端映射和流程来源一致性检查记录。 |
| [results/improvement_verify_multitask_v3/summary_dev.json](../results/improvement_verify_multitask_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_v3/summary_test_id.json](../results/improvement_verify_multitask_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_v3/summary_test_ood.json](../results/improvement_verify_multitask_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_v3/verification_dev.csv](../results/improvement_verify_multitask_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_v3/verification_test_id.csv](../results/improvement_verify_multitask_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_v3/verification_test_ood.csv](../results/improvement_verify_multitask_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_multitask_zero_bias_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_multitask_zero_bias_v3/metrics_dev.csv](../results/improvement_verify_multitask_zero_bias_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_zero_bias_v3/metrics_test_id.csv](../results/improvement_verify_multitask_zero_bias_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_zero_bias_v3/metrics_test_ood.csv](../results/improvement_verify_multitask_zero_bias_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_multitask_zero_bias_v3/review_dev.json](../results/improvement_verify_multitask_zero_bias_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_zero_bias_v3/review_test_id.json](../results/improvement_verify_multitask_zero_bias_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_zero_bias_v3/review_test_ood.json](../results/improvement_verify_multitask_zero_bias_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_multitask_zero_bias_v3/summary_dev.json](../results/improvement_verify_multitask_zero_bias_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_zero_bias_v3/summary_test_id.json](../results/improvement_verify_multitask_zero_bias_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_zero_bias_v3/summary_test_ood.json](../results/improvement_verify_multitask_zero_bias_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/summary.json](../results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_multitask_zero_bias_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/summary.json](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/summary.json](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_multitask_zero_bias_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_multitask_zero_bias_v3/verification_dev.csv](../results/improvement_verify_multitask_zero_bias_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_zero_bias_v3/verification_test_id.csv](../results/improvement_verify_multitask_zero_bias_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_multitask_zero_bias_v3/verification_test_ood.csv](../results/improvement_verify_multitask_zero_bias_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_relation_set_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_relation_set_v3/metrics_dev.csv](../results/improvement_verify_relation_set_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_relation_set_v3/metrics_test_id.csv](../results/improvement_verify_relation_set_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_relation_set_v3/metrics_test_ood.csv](../results/improvement_verify_relation_set_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_relation_set_v3/review_dev.json](../results/improvement_verify_relation_set_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_relation_set_v3/review_test_id.json](../results/improvement_verify_relation_set_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_relation_set_v3/review_test_ood.json](../results/improvement_verify_relation_set_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_relation_set_v3/summary_dev.json](../results/improvement_verify_relation_set_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_relation_set_v3/summary_test_id.json](../results/improvement_verify_relation_set_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_relation_set_v3/summary_test_ood.json](../results/improvement_verify_relation_set_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_relation_set_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_relation_set_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_relation_set_v3/t5_base/dev/summary.json](../results/improvement_verify_relation_set_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_relation_set_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_relation_set_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_relation_set_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_relation_set_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_relation_set_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_id/summary.json](../results/improvement_verify_relation_set_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_relation_set_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_relation_set_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_relation_set_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_ood/summary.json](../results/improvement_verify_relation_set_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_relation_set_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_relation_set_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_relation_set_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_relation_set_v3/verification_dev.csv](../results/improvement_verify_relation_set_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_relation_set_v3/verification_test_id.csv](../results/improvement_verify_relation_set_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_relation_set_v3/verification_test_ood.csv](../results/improvement_verify_relation_set_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_relation_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_relation_v3/metrics_dev.csv](../results/improvement_verify_relation_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_relation_v3/metrics_test_id.csv](../results/improvement_verify_relation_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_relation_v3/metrics_test_ood.csv](../results/improvement_verify_relation_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_relation_v3/review_dev.json](../results/improvement_verify_relation_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_relation_v3/review_test_id.json](../results/improvement_verify_relation_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_relation_v3/review_test_ood.json](../results/improvement_verify_relation_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_relation_v3/summary_dev.json](../results/improvement_verify_relation_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_relation_v3/summary_test_id.json](../results/improvement_verify_relation_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_relation_v3/summary_test_ood.json](../results/improvement_verify_relation_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_relation_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_relation_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_relation_v3/t5_base/dev/summary.json](../results/improvement_verify_relation_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_relation_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_relation_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_relation_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_relation_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_relation_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_relation_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_relation_v3/t5_base/test_id/summary.json](../results/improvement_verify_relation_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_relation_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_relation_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_relation_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_relation_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_relation_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_relation_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_relation_v3/t5_base/test_ood/summary.json](../results/improvement_verify_relation_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_relation_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_relation_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_relation_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_relation_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_relation_v3/verification_dev.csv](../results/improvement_verify_relation_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_relation_v3/verification_test_id.csv](../results/improvement_verify_relation_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_relation_v3/verification_test_ood.csv](../results/improvement_verify_relation_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_rule_facts_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_rule_facts_v3/metrics_dev.csv](../results/improvement_verify_rule_facts_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_rule_facts_v3/metrics_test_id.csv](../results/improvement_verify_rule_facts_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_rule_facts_v3/metrics_test_ood.csv](../results/improvement_verify_rule_facts_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_rule_facts_v3/review_dev.json](../results/improvement_verify_rule_facts_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_rule_facts_v3/review_test_id.json](../results/improvement_verify_rule_facts_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_rule_facts_v3/review_test_ood.json](../results/improvement_verify_rule_facts_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_rule_facts_v3/summary_dev.json](../results/improvement_verify_rule_facts_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_rule_facts_v3/summary_test_id.json](../results/improvement_verify_rule_facts_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_rule_facts_v3/summary_test_ood.json](../results/improvement_verify_rule_facts_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_rule_facts_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_rule_facts_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_rule_facts_v3/t5_base/dev/summary.json](../results/improvement_verify_rule_facts_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_rule_facts_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_rule_facts_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_rule_facts_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_rule_facts_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_rule_facts_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_id/summary.json](../results/improvement_verify_rule_facts_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_rule_facts_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_rule_facts_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_rule_facts_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_ood/summary.json](../results/improvement_verify_rule_facts_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_rule_facts_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_rule_facts_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_rule_facts_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_rule_facts_v3/verification_dev.csv](../results/improvement_verify_rule_facts_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_rule_facts_v3/verification_test_id.csv](../results/improvement_verify_rule_facts_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_rule_facts_v3/verification_test_ood.csv](../results/improvement_verify_rule_facts_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/improvement_verify_state_v3/（24个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/improvement_verify_state_v3/metrics_dev.csv](../results/improvement_verify_state_v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_state_v3/metrics_test_id.csv](../results/improvement_verify_state_v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_state_v3/metrics_test_ood.csv](../results/improvement_verify_state_v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/improvement_verify_state_v3/review_dev.json](../results/improvement_verify_state_v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_state_v3/review_test_id.json](../results/improvement_verify_state_v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_state_v3/review_test_ood.json](../results/improvement_verify_state_v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/improvement_verify_state_v3/summary_dev.json](../results/improvement_verify_state_v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_state_v3/summary_test_id.json](../results/improvement_verify_state_v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_state_v3/summary_test_ood.json](../results/improvement_verify_state_v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/improvement_verify_state_v3/t5_base/dev/cases.jsonl.gz](../results/improvement_verify_state_v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_state_v3/t5_base/dev/summary.json](../results/improvement_verify_state_v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_state_v3/t5_base/dev/task_record_audit.json](../results/improvement_verify_state_v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_state_v3/t5_base/dev/verification_cases.jsonl.gz](../results/improvement_verify_state_v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_state_v3/t5_base/test_id/cases.jsonl.gz](../results/improvement_verify_state_v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_state_v3/t5_base/test_id/summary.json](../results/improvement_verify_state_v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_state_v3/t5_base/test_id/task_record_audit.json](../results/improvement_verify_state_v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_state_v3/t5_base/test_id/verification_cases.jsonl.gz](../results/improvement_verify_state_v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_state_v3/t5_base/test_ood/cases.jsonl.gz](../results/improvement_verify_state_v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/improvement_verify_state_v3/t5_base/test_ood/summary.json](../results/improvement_verify_state_v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/improvement_verify_state_v3/t5_base/test_ood/task_record_audit.json](../results/improvement_verify_state_v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/improvement_verify_state_v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/improvement_verify_state_v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/improvement_verify_state_v3/verification_dev.csv](../results/improvement_verify_state_v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_state_v3/verification_test_id.csv](../results/improvement_verify_state_v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/improvement_verify_state_v3/verification_test_ood.csv](../results/improvement_verify_state_v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

<details>
<summary>results/v3/（62个文件）</summary>

| 文件 | 功能 |
| --- | --- |
| [results/v3/analysis_summary.json](../results/v3/analysis_summary.json) | 基线12组评价的汇总分析、数据统计及详细指标。 |
| [results/v3/flan_t5_base/dev/cases.jsonl.gz](../results/v3/flan_t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/flan_t5_base/dev/summary.json](../results/v3/flan_t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/flan_t5_base/dev/task_record_audit.json](../results/v3/flan_t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/flan_t5_base/dev/verification_cases.jsonl.gz](../results/v3/flan_t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/flan_t5_base/test_id/cases.jsonl.gz](../results/v3/flan_t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/flan_t5_base/test_id/summary.json](../results/v3/flan_t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/flan_t5_base/test_id/task_record_audit.json](../results/v3/flan_t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/flan_t5_base/test_id/verification_cases.jsonl.gz](../results/v3/flan_t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/flan_t5_base/test_ood/cases.jsonl.gz](../results/v3/flan_t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/flan_t5_base/test_ood/summary.json](../results/v3/flan_t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/flan_t5_base/test_ood/task_record_audit.json](../results/v3/flan_t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/flan_t5_base/test_ood/verification_cases.jsonl.gz](../results/v3/flan_t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/flan_t5_small/dev/cases.jsonl.gz](../results/v3/flan_t5_small/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/flan_t5_small/dev/summary.json](../results/v3/flan_t5_small/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/flan_t5_small/dev/task_record_audit.json](../results/v3/flan_t5_small/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/flan_t5_small/dev/verification_cases.jsonl.gz](../results/v3/flan_t5_small/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/flan_t5_small/test_id/cases.jsonl.gz](../results/v3/flan_t5_small/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/flan_t5_small/test_id/summary.json](../results/v3/flan_t5_small/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/flan_t5_small/test_id/task_record_audit.json](../results/v3/flan_t5_small/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/flan_t5_small/test_id/verification_cases.jsonl.gz](../results/v3/flan_t5_small/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/flan_t5_small/test_ood/cases.jsonl.gz](../results/v3/flan_t5_small/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/flan_t5_small/test_ood/summary.json](../results/v3/flan_t5_small/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/flan_t5_small/test_ood/task_record_audit.json](../results/v3/flan_t5_small/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/flan_t5_small/test_ood/verification_cases.jsonl.gz](../results/v3/flan_t5_small/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/metrics_dev.csv](../results/v3/metrics_dev.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/v3/metrics_test_id.csv](../results/v3/metrics_test_id.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/v3/metrics_test_ood.csv](../results/v3/metrics_test_ood.csv) | 直接／修复路径的成功、可行、最优性、长度、接口与任务分项指标。 |
| [results/v3/model_selection_dev.json](../results/v3/model_selection_dev.json) | 只依据开发结果的四模型排序及主模型选择记录。 |
| [results/v3/review_dev.json](../results/v3/review_dev.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/v3/review_test_id.json](../results/v3/review_test_id.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/v3/review_test_ood.json](../results/v3/review_test_ood.json) | 该分区保存预测的CPU重放、计数和协议核验结果。 |
| [results/v3/summary_dev.json](../results/v3/summary_dev.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/v3/summary_test_id.json](../results/v3/summary_test_id.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/v3/summary_test_ood.json](../results/v3/summary_test_ood.json) | 该分区已完成模型／配置的完整汇总指标与运行状态。 |
| [results/v3/t5_base/dev/cases.jsonl.gz](../results/v3/t5_base/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/t5_base/dev/summary.json](../results/v3/t5_base/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/t5_base/dev/task_record_audit.json](../results/v3/t5_base/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/t5_base/dev/verification_cases.jsonl.gz](../results/v3/t5_base/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/t5_base/test_id/cases.jsonl.gz](../results/v3/t5_base/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/t5_base/test_id/summary.json](../results/v3/t5_base/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/t5_base/test_id/task_record_audit.json](../results/v3/t5_base/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/t5_base/test_id/verification_cases.jsonl.gz](../results/v3/t5_base/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/t5_base/test_ood/cases.jsonl.gz](../results/v3/t5_base/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/t5_base/test_ood/summary.json](../results/v3/t5_base/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/t5_base/test_ood/task_record_audit.json](../results/v3/t5_base/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/t5_base/test_ood/verification_cases.jsonl.gz](../results/v3/t5_base/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/t5_small/dev/cases.jsonl.gz](../results/v3/t5_small/dev/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/t5_small/dev/summary.json](../results/v3/t5_small/dev/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/t5_small/dev/task_record_audit.json](../results/v3/t5_small/dev/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/t5_small/dev/verification_cases.jsonl.gz](../results/v3/t5_small/dev/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/t5_small/test_id/cases.jsonl.gz](../results/v3/t5_small/test_id/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/t5_small/test_id/summary.json](../results/v3/t5_small/test_id/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/t5_small/test_id/task_record_audit.json](../results/v3/t5_small/test_id/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/t5_small/test_id/verification_cases.jsonl.gz](../results/v3/t5_small/test_id/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/t5_small/test_ood/cases.jsonl.gz](../results/v3/t5_small/test_ood/cases.jsonl.gz) | 完整逐例预测证据；按所在目录保存初始路径、验证结果、修复输出或候选／轮次信息。 |
| [results/v3/t5_small/test_ood/summary.json](../results/v3/t5_small/test_ood/summary.json) | 单模型、单分区（及指定配置）的完整指标、分母、成本和方法元数据。 |
| [results/v3/t5_small/test_ood/task_record_audit.json](../results/v3/t5_small/test_ood/task_record_audit.json) | 820个调用位与200独立样本、共享子集及跳过状态的计数审计。 |
| [results/v3/t5_small/test_ood/verification_cases.jsonl.gz](../results/v3/t5_small/test_ood/verification_cases.jsonl.gz) | C140固定候选的逐例模型验证输出、真值及适用的诊断细节。 |
| [results/v3/verification_dev.csv](../results/v3/verification_dev.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/v3/verification_test_id.csv](../results/v3/verification_test_id.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |
| [results/v3/verification_test_ood.csv](../results/v3/verification_test_ood.csv) | 原候选有效性、Macro-F1、首错定位、类型及联合诊断指标。 |

</details>

