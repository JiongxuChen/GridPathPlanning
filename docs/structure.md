# 项目文件结构与阅读导航

## 1. 总体布局与范围

本文描述项目工作目录。代码、配方、固定输入与结果相互分离；公开仓库会排除本地权重、日志、恢复缓存、参考仓库、归档和报告材料。工作目录中的普通逐例JSON在公开副本中可能压缩为同级`cases.jsonl.gz`／`verification_cases.jsonl.gz`，以该副本的复现说明为准。

下文逐项说明维护中的代码、入口、配置和文档；大量按模型／分区／sample_id重复产生的文件使用路径模板解释，不逐一列出数千条样本文件。模板中的`<model>`为四模型之一，`<split>`为分区，`<variant>`为消融或修复预算。

```text
项目根目录/
├── README.md、plan.md                   # 项目入口与任务路线
├── pyproject.toml、requirements*.txt    # 包安装与依赖
├── configs/                            # 数据、模型、训练、校准和修复配方
├── data/                               # 固定6×6输入、构造上下文和独立7×7测试
├── src/
│   ├── baseline/                       # 基线、执行器、BFS与共用基础设施
│   ├── improve_verify/                 # pathwise验证改进与2×2消融
│   ├── improve_repair/                 # 验证引导的有限轮候选修复
│   └── test_7x7/                       # 独立尺寸迁移测试
├── scripts/                            # 公开命令入口与资源工具
├── tests/                              # CPU软件检查
├── docs/                               # 数据、方法、结果、案例与复现说明
├── manifests/                          # 数据／权重／来源证据与资源账本
├── results/                            # 汇总指标、逐例预测与离线诊断
├── models/                             # 本地预训练资源
├── checkpoints/                        # 本地微调权重及训练恢复状态
├── logs/                               # 终端运行日志
├── third_party/                        # 固定上游代码副本
├── github_repository/                  # 队友仓库参考副本，不属于主线依赖
├── archive/                            # 归档实验，不参与当前实现
```

主线依赖方向为`baseline → improve_verify → improve_repair`：箭头表示后者可以复用前者；baseline不反向依赖改进方法。`test_7x7`调用三个主线包，三个主线包不导入`test_7x7`。执行器与BFS用于构造、评分和明确标注的执行器反馈分支；神经验证预测不读取真实执行标签。

## 2. 根文件、文档与运行入口

### 根目录文件

| 文件 | 功能 |
| --- | --- |
| [README.md](../README.md) | 项目摘要、方法入口及主要文档导航 |
| [plan.md](../plan.md) | 主线推进顺序、研究范围与实验口径 |
| [pyproject.toml](../pyproject.toml) | Python包元信息、四个源码包的发现及pytest配置 |
| [requirements.txt](../requirements.txt) | 主要依赖及版本要求 |
| [requirements-lock.txt](../requirements-lock.txt) | 依赖版本快照，用于核对复现环境 |
| [.gitignore](../.gitignore) | 排除权重、日志、缓存、归档和本地资源等文件 |

### docs中的说明

| 文档 | 内容 |
| --- | --- |
| [phase1.md](phase1.md) | 环境、固定模型与资源准备 |
| [phase2.md](phase2.md) | 官方执行器语义、严格适配、BFS及指标检查 |
| [phase3.md](phase3.md) | 6×6 G3000/V1000训练与G60+C140开发／单错／双错构造 |
| [phase4.md](phase4.md) | 四模型生成、朴素验证及四路线基线修复 |
| [improvement_verify_multitask_pathwise.md](improvement_verify_multitask_pathwise.md) | 路径级多任务验证的模型、损失、tracker×calibration消融与结果 |
| [improvement_repair_iterative_after_multitask_pathwise.md](improvement_repair_iterative_after_multitask_pathwise.md) | 冻结验证器后的三种候选预算、两反馈×两策略与结果 |
| [pipeline_results.md](pipeline_results.md) | 贯通基线—验证—修复的对照和开发集选择依据 |
| [case_studies.md](case_studies.md) | 6×6主线具体案例、执行轨迹及证据 |
| [test_7x7.md](test_7x7.md) | 尺寸外测试、接口适配、22组结果、辅助统计修正及7×7案例 |
| [reproduce.md](reproduce.md) | 环境、资源、训练、评价和独立复现的执行顺序 |
| [structure.md](structure.md) | 本文件：项目全目录和各类文件的用途 |

### scripts中的入口

| 入口 | 功能 |
| --- | --- |
| [scripts/prepare_data.py](../scripts/prepare_data.py) | CPU构造／核验6×6固定数据 |
| [scripts/baseline.py](../scripts/baseline.py) | 基线Python CLI：准备、训练、开发评价、测试、重放和汇总 |
| [scripts/run_baseline.sh](../scripts/run_baseline.sh) | 基线Conda封装与日志重定向 |
| [scripts/improvement_verify_multitask_pathwise.py](../scripts/improvement_verify_multitask_pathwise.py) | 验证改进Python CLI：两网络训练、原分数、校准及四消融评价 |
| [scripts/run_improvement_verify_multitask_pathwise.sh](../scripts/run_improvement_verify_multitask_pathwise.sh) | 验证改进Conda封装 |
| [scripts/improvement_repair_iterative_after_multitask_pathwise.py](../scripts/improvement_repair_iterative_after_multitask_pathwise.py) | 修复改进Python CLI：三候选预算的准备、评价与测试 |
| [scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh](../scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh) | 修复改进Conda封装 |
| [scripts/test_7x7.py](../scripts/test_7x7.py) | 独立7×7 CLI：准备、基线、验证、修复、汇总、重放和辅助统计维护 |
| [scripts/run_test_7x7.sh](../scripts/run_test_7x7.sh) | 7×7 Conda封装；日志写入logs/test_7x7 |
| [scripts/summarize_pipeline.py](../scripts/summarize_pipeline.py) | 只读现有6×6指标，生成全流程对照和开发选择依据 |
| [scripts/analyze_cases.py](../scripts/analyze_cases.py) | 从6×6保存预测生成主线案例证据，不运行模型 |
| [scripts/create_run.py](../scripts/create_run.py) | 创建仓库外独立复现目录，不复制权重、结果、校准锁或历史成本 |
| [scripts/resources/fetch_pinned_models.py](../scripts/resources/fetch_pinned_models.py) | 按模型清单下载固定revision资源并核对SHA256 |
| [scripts/resources/prepare_models.py](../scripts/resources/prepare_models.py) | 资源下载、续传与完整性检查的底层工具 |
| [scripts/resources/inspect_upstream.py](../scripts/resources/inspect_upstream.py) | 有限检查固定上游函数，不启动上游批量运行 |
| [scripts/resources/check_phase2.py](../scripts/resources/check_phase2.py) | 有界CPU执行器与BFS一致性检查 |

Shell入口负责环境和日志，算法实现在src；不建议绕过CLI直接调用训练内部函数。正式运行顺序见[复现指南](reproduce.md)，7×7的完整命令见[test_7x7](test_7x7.md)。

## 3. 配置与固定数据

### configs中的文件

| 路径 | 用途 |
| --- | --- |
| [configs/dataset.yaml](../configs/dataset.yaml) | 6×6训练／开发／单错／双错配额、错误类型与硬负例设置 |
| [configs/baselines/models.yaml](../configs/baselines/models.yaml) | T5-small/base和Flan-T5-small/base的模型注册与默认设置 |
| [configs/baseline/training.yaml](../configs/baseline/training.yaml) | 基线优化、批量、三遍预算与解码设置 |
| [configs/baseline/primary_model.json](../configs/baseline/primary_model.json) | 仅依据开发集确定的主要模型选择证据 |
| [configs/tracker.yaml](../configs/tracker.yaml) | 学习式tracker的网络、状态与空间监督基础设置 |
| [configs/pathwise_tracker.yaml](../configs/pathwise_tracker.yaml) | 带tracker分支的路径级目标与训练配方 |
| [configs/pathwise.yaml](../configs/pathwise.yaml) | tracker×calibration研究与无tracker分支设置 |
| [configs/iterative_repair.yaml](../configs/iterative_repair.yaml) | 三种修复预算、候选约束、保留和停止策略 |
| [configs/test_7x7.yaml](../configs/test_7x7.yaml) | 固定7×7样本配额、障碍、分区、模型、尺寸适配与实验矩阵 |
| [configs/project.json](../configs/project.json) | 环境及项目级默认配置；公开副本使用通用环境设置 |
| configs/improvement_verify_multitask_pathwise/study/&lt;model&gt;/tracker或no_tracker/calibration.json | 两个源网络各自的6×6开发校准偏置与来源，不是7×7重新拟合 |
| configs/improvement_verify_multitask_pathwise/&lt;model&gt;/balanced/calibration.json | tracker分支的底层校准证据，study层负责完整2×2组织 |

### data中的实例与视图

主线训练为`train_generate.jsonl`3000条和`train_verify.jsonl`1000条。每个6×6开发／测试分区为G60＋C140＝200独立实例；C140含有效60和无效80。`test_id`表示6×6单错测试，`test_ood`表示6×6双错测试，不表示7×7。

| 路径模板 | 内容／计数 |
| --- | --- |
| data/shared/train_generate.jsonl、train_verify.jsonl | 生成和验证的训练输入—输出记录 |
| data/shared/&lt;split&gt;_generate.jsonl | dev／test_id／test_ood各60条生成题 |
| data/shared/&lt;split&gt;_verify.jsonl | 各140条独立候选，验证Macro-F1分母140 |
| data/shared/&lt;split&gt;_repair_seeds.jsonl | 同一C140中的无效80；不是新增80独立样本 |
| data/shared/&lt;split&gt;_samples.jsonl | G60＋C140的200独立实例合并视图 |
| data/shared/&lt;split&gt;_records.jsonl | 820个逻辑调用位／任务视图；不是820个独立实例，也不等于实际模型前向数 |
| [data/construction/context.json](../data/construction/context.json) | 冻结采样上下文和预留环境身份，不是额外训练子集 |
| data/test_7x7/test_single_*.jsonl、test_double_*.jsonl | 单错和双错各G60＋C140，沿用上述五种视图，不含训练或开发集 |

各方法共享同一批候选，四种修复路线也共享无效80。G派生验证／修复使用生成题及其实际模型输出，不新增独立环境。7×7两面板共享环境、G及有效C，受控无效候选的扰动数不同。详细构造及配对语义见[数据说明](phase3.md)与[7×7说明](test_7x7.md)。

## 4. src逐模块说明

所有目录中的`__init__.py`声明Python包；`improve_verify/pathwise_study/__init__.py`还定义四种消融配置及源网络映射。以下逐项列出其他维护模块。短文件名均相对于小节给出的完整目录。

### src/baseline

| 模块 | 职责 |
| --- | --- |
| [cli.py](../src/baseline/cli.py) | v3独立入口：四模型、G60+C140、C-invalid80共用四路修复。 |
| [config.py](../src/baseline/config.py) | 模型配置、预训练来源、训练绑定、完成检查点与资源预算 |
| [data.py](../src/baseline/data.py) | G60+C140：200独立记录；同一C-invalid80共享验证和四路修复。 |
| [evaluation.py](../src/baseline/evaluation.py) | G60/C140/C80完整基线评价、逻辑调用位、逐例保存与结果重放 |
| [ledger.py](../src/baseline/ledger.py) | 独立样本≤200；派生验证和共享方法输入只计调用，不重复占样本配额。 |
| [preparation.py](../src/baseline/preparation.py) | CPU准备：构造/审计数据、检查本地分词与磁盘；不训练、不运行模型前向。 |
| [training.py](../src/baseline/training.py) | 从原始检查点训练G/两种V，固定三遍末权重；没有性能门槛或best搜索。 |
| [verifiers.py](../src/baseline/verifiers.py) | 朴素序列到序列验证；不使用逐步结构化改进或执行器预测。 |

### src/baseline/common

| 模块 | 职责 |
| --- | --- |
| [bfs.py](../src/baseline/common/bfs.py) | 仅用于数据审计和评估的四邻域最短路，不参与模型推理。 |
| [corruptions.py](../src/baseline/common/corruptions.py) | 在原路径坐标系中施加受控错误，并保存可复算的反事实编辑。 |
| [data_schema.py](../src/baseline/common/data_schema.py) | 环境标识、布局归属与网格序列化的稳定数据协议。 |
| [evaluation.py](../src/baseline/common/evaluation.py) | 通用路径评价：执行器验证、单次提示修复与前缀续写，以及细粒度指标。 |
| [executor.py](../src/baseline/common/executor.py) | 保留官方完整序列终点语义，显式补充严格词法和首次错误轨迹。 |
| [format_prompt.py](../src/baseline/common/format_prompt.py) | 仅整理候选动作格式，不计算状态或规则事实。 |
| [inference.py](../src/baseline/common/inference.py) | T5严格解码与完整序列评分；不清洗特殊token，不自动截断。 |
| [metrics.py](../src/baseline/common/metrics.py) | 明确记录分母的离线指标，不调用规划器或真实标签生成器。 |
| [official.py](../src/baseline/common/official.py) | 仅为离线一致性检查加载固定上游函数，不运行其顶层批处理。 |
| [prompts.py](../src/baseline/common/prompts.py) | 固定boundary表示；不读取参考动作、标签或最短距离。 |
| [provenance.py](../src/baseline/common/provenance.py) | 已完成产物的显式来源兼容登记与严格哈希检查；不以改名冒充重新训练 |
| [resources.py](../src/baseline/common/resources.py) | 累计GPU会话账本、时间上限与中断会话登记 |
| [task_prompts.py](../src/baseline/common/task_prompts.py) | 普通网格描述＋候选；不包含位移轨迹、障碍偏移或逐步标签。 |
| [training_config.py](../src/baseline/common/training_config.py) | 统一IO、哈希与当前四模型注册；不包含历史实验调度。 |
| [training_helpers.py](../src/baseline/common/training_helpers.py) | 通用训练与原子快照工具。 |
| [types.py](../src/baseline/common/types.py) | 网格、坐标与四类执行错误的统一定义。 |

### src/baseline/planning

| 模块 | 职责 |
| --- | --- |
| [events.py](../src/baseline/planning/events.py) | 一次原子扰动≠一次token编辑；往返块两动作相互约束，OOD为两次独立事件。 |
| [model.py](../src/baseline/planning/model.py) | 预训练T5编码器＋六类标注头；类别与首次失败均来自神经预测。 |
| [protocol.py](../src/baseline/planning/protocol.py) | 推理表示与预测聚合；不调用执行器、不读取标签、不检查环境合法性。 |
| [verification.py](../src/baseline/planning/verification.py) | 语言模型验证推理及离线评分；predict不调用执行器或真值。 |

### src/baseline/records

| 模块 | 职责 |
| --- | --- |
| [data.py](../src/baseline/records/data.py) | 当前任务的序列化、逐步标签与冻结构造输入。 |

### src/baseline/support

| 模块 | 职责 |
| --- | --- |
| [feedback.py](../src/baseline/support/feedback.py) | 生成—验证—修复共有流程；朴素与结构化验证器共用相同修复及汇总逻辑。 |
| [layout.py](../src/baseline/support/layout.py) | 主线物理路径解析；兼容标记不产生另一份实现或实验。 |

### src/improve_repair/action_decoding

| 模块 | 职责 |
| --- | --- |
| [constraints.py](../src/improve_repair/action_decoding/constraints.py) | 不访问地图的动作词语法约束与token前缀树 |
| [prefix.py](../src/improve_repair/action_decoding/prefix.py) | 依据外部提供的验证标签保留前缀、构造局部续写提示 |
| [selection.py](../src/improve_repair/action_decoding/selection.py) | 神经选择器不读取执行器结果；覆盖统计由外层离线评分。 |

### src/improve_repair/iterative_repair

| 模块 | 职责 |
| --- | --- |
| [experiment.py](../src/improve_repair/iterative_repair/experiment.py) | 完整修复组织：数据绑定、三预算、逐例构造、配对比较、评价与CPU重放 |
| [policy.py](../src/improve_repair/iterative_repair/policy.py) | 仅由模型证据推进搜索；真值评分在整条路线确定后进行。 |
| [predictor.py](../src/improve_repair/iterative_repair/predictor.py) | 确定性候选束生成、每请求长度／候选限制与冻结模型缓存 |
| [source.py](../src/improve_repair/iterative_repair/source.py) | 从基线生成及完整pathwise验证读取原候选、反馈与碰撞诊断证据 |
| [verifier.py](../src/improve_repair/iterative_repair/verifier.py) | 新候选使用冻结pathwise main同一BF16前向＋保存概率的四偏置解码。 |

### src/improve_verify

| 模块 | 职责 |
| --- | --- |
| [local_calibration.py](../src/improve_verify/local_calibration.py) | 只接收开发记录的四维偏置校准；不会接收网格或执行器供判定。 |

### src/improve_verify/coordinate_heads

| 模块 | 职责 |
| --- | --- |
| [model.py](../src/improve_verify/coordinate_heads/model.py) | T5编码器＋预测坐标的可微融合＋诊断头；没有几何执行规则。 |
| [objective.py](../src/improve_verify/coordinate_heads/objective.py) | 同记录坐标辅助监督。 |
| [targets.py](../src/improve_verify/coordinate_heads/targets.py) | 仅构造训练/离线评分标签；不得在模型预测时调用。 |

### src/improve_verify/pathwise_study

| 模块 | 职责 |
| --- | --- |
| [cli.py](../src/improve_verify/pathwise_study/cli.py) | 独立pathwise方法的tracker × calibration四组消融。 |
| [config.py](../src/improve_verify/pathwise_study/config.py) | 两分支训练配置、完成权重、开发冻结及测试使用身份 |
| [network.py](../src/improve_verify/pathwise_study/network.py) | 无tracker：格式输入、独立神经坐标头与同一个pathwise诊断目标。 |
| [reporting.py](../src/improve_verify/pathwise_study/reporting.py) | pathwise内部2×2消融、逐例复核和完整验证指标。 |
| [runtime.py](../src/improve_verify/pathwise_study/runtime.py) | 无tracker等源分数、校准文件与四配置结果的运行和复用 |
| [training.py](../src/improve_verify/pathwise_study/training.py) | 无tracker分支独立三遍训练；不续训其他验证方法的权重。 |

### src/improve_verify/pathwise_tracker

| 模块 | 职责 |
| --- | --- |
| [calibration.py](../src/improve_verify/pathwise_tracker/calibration.py) | 仅用开发200记录拟合原四偏置；逐步argmax并返回最早模型错误。 |
| [config.py](../src/improve_verify/pathwise_tracker/config.py) | tracker训练配方、固定记录、来源、权重和设备／预算检查 |
| [objective.py](../src/improve_verify/pathwise_tracker/objective.py) | 二元结论平衡＋最难合法位置监督；不增加训练记录或输入事实。 |
| [reporting.py](../src/improve_verify/pathwise_tracker/reporting.py) | 原候选验证的分面指标。 |
| [runtime.py](../src/improve_verify/pathwise_tracker/runtime.py) | tracker源推理、开发校准、冻结及评价 |
| [training.py](../src/improve_verify/pathwise_tracker/training.py) | 独立原始初始化、V1000最多三遍；原有模型与运行目录只读。 |

### src/improve_verify/tracker_components

| 模块 | 职责 |
| --- | --- |
| [config.py](../src/improve_verify/tracker_components/config.py) | 路径级递推网络的固定结构配置。 |
| [diagnostics.py](../src/improve_verify/tracker_components/diagnostics.py) | 模型状态与空间头的离线评价；不回填预测。 |
| [features.py](../src/improve_verify/tracker_components/features.py) | 静态输入抄录与离线辅助标签严格分离；预测不计算执行轨迹。 |
| [model.py](../src/improve_verify/tracker_components/model.py) | 可学习动作位移递推；空间关系由神经头判断，无执行器/规则标签回填。 |
| [objective.py](../src/improve_verify/tracker_components/objective.py) | 同一条V记录内的诊断、状态和空间辅助监督，不增加训练记录或遍历。 |
| [training.py](../src/improve_verify/tracker_components/training.py) | 更新暴露计数与原子开发诊断。 |
| [verification.py](../src/improve_verify/tracker_components/verification.py) | 一次神经前向同时预测状态与诊断；没有执行器或坐标真值输入。 |

### src/test_7x7

| 模块 | 职责 |
| --- | --- |
| [cli.py](../src/test_7x7/cli.py) | 7×7测试入口；没有训练、校准拟合或模型选择命令。 |
| [config.py](../src/test_7x7/config.py) | 额外迁移评价的固定来源、独立目录与累计资源预算。 |
| [data.py](../src/test_7x7/data.py) | 7×7单错／双错固定测试面板；纯CPU，不改变任何6×6记录。 |
| [maintenance.py](../src/test_7x7/maintenance.py) | 仅CPU修正已保存的辅助统计，保留全部神经预测与核心评价。 |
| [reporting.py](../src/test_7x7/reporting.py) | 与6×6同口径的细分导出及跨尺寸描述性比较；不使用7×7选参。 |
| [runtime.py](../src/test_7x7/runtime.py) | 7×7正式推理：同一6×6模型、同一开发偏置，结果单独保存。 |
| [verifier.py](../src/test_7x7/verifier.py) | 冻结6×6网络的尺寸适配；只输入公开网格尺寸，不计算真实路径状态。 |

## 5. results：从汇总到逐例证据

### 6×6主线结果

| 目录／文件 | 内容 |
| --- | --- |
| results/README.md | 结果口径和文件阅读入口 |
| results/baseline/metrics_&lt;split&gt;.csv | 四模型直接生成与四路线修复的成功、可行、最优和分母 |
| results/baseline/verification_&lt;split&gt;.csv | 朴素模型／执行器的C140、原G及无效80验证指标 |
| results/baseline/summary_&lt;split&gt;.json、review_&lt;split&gt;.json | 跨模型完整汇总和CPU重放状态 |
| results/baseline/&lt;model&gt;/&lt;split&gt;/ | 单模型逐例、完整汇总、来源绑定与调用位审计 |
| results/improvement_verify_multitask_pathwise/raw/ | 两源网络在6×6各分区的未校准预测；tracker底层目录可能使用balanced标记 |
| results/improvement_verify_multitask_pathwise/&lt;model&gt;/&lt;split&gt;/&lt;variant&gt;/ | main、no_tracker、no_calibration、no_tracker_no_calibration的逐例解码及指标 |
| results/improvement_verify_multitask_pathwise/verification_&lt;split&gt;.csv、by_error_&lt;split&gt;.csv | 验证总体和各首错类型指标；完整子组见summary |
| results/improvement_verify_multitask_pathwise/protocols/ | 开发冻结、校准和测试使用的来源／协议记录 |
| results/improvement_repair_iterative_after_multitask_pathwise/&lt;model&gt;/&lt;split&gt;/&lt;variant&gt;/ | single3／single6／iterative3完整候选、轮次与结果 |
| results/improvement_repair_iterative_after_multitask_pathwise/*_&lt;split&gt;.csv | 路径、验证、错误类型、候选覆盖、新候选诊断、轮次和成本；名称含义见下表 |
| [results/comparison/pipeline.csv](../results/comparison/pipeline.csv) | 基线—验证改进—修复改进的端到端路径指标 |
| [results/comparison/verification.csv](../results/comparison/verification.csv) | 原C与G派生验证的贯通对照 |
| [results/comparison/selection.json](../results/comparison/selection.json) | 只基于开发成绩的最终方法选择依据 |
| [results/analysis/cases.json](../results/analysis/cases.json) | 6×6案例、具体sample_id及保存的路径轨迹 |

### 7×7目录及汇总表

| 路径 | 用途 |
| --- | --- |
| results/test_7x7/baseline/&lt;model&gt;/&lt;split&gt;/ | 四模型的7×7基线生成、朴素验证、提示／前缀修复 |
| results/test_7x7/verify_raw/&lt;model&gt;/&lt;split&gt;/&lt;geometry&gt;/&lt;network&gt;/ | 两源网络未校准证据 |
| results/test_7x7/verify/&lt;model&gt;/&lt;split&gt;/&lt;geometry&gt;/&lt;variant&gt;/ | 四种验证配置最终报告 |
| results/test_7x7/repair/&lt;model&gt;/&lt;split&gt;/&lt;geometry&gt;/&lt;variant&gt;/ | 三修复预算，各两反馈×grammar／hard |
| results/test_7x7/summary.json | 所请求矩阵的完整性、完成组数与缺失组 |
| metrics.csv | G及受控无效80的直接／修复路径指标 |
| verification.csv、by_error.csv | 原候选验证和按错误类型拆分的验证／修复指标 |
| candidate_verification.csv | 新生成修复候选的验证能力，不是原G诊断的重复值 |
| pool_diagnostics.csv | 候选覆盖、重复、成功候选漏选和候选数量 |
| rounds.csv、paired_budgets.csv | 每轮增损与三个预算逐样本配对比较 |
| costs.csv | 实际调用、缓存命中、会话时间与显存峰值 |
| strata.csv | 参考路径使用新增行列／仍在旧范围内的离线分组 |
| comparison_6x6.csv | 6×6与7×7不同环境之间的描述性指标比较，非逐样本配对 |
表中无目录前缀的CSV均在results/test_7x7；6×6修复目录也使用metrics、verification、by_error、candidate_verification、pool_diagnostics、rounds、costs这些名称，并附分区后缀。`geometry`当前默认size_aware，fixed6_boundary为单独的可选诊断，不能混为同一实验结果。

### 一组运行产物内部如何阅读

| 文件／目录 | 功能 |
| --- | --- |
| summary.json | 完整指标、分面、实际分母、配置、来源与逐例文件哈希 |
| cases/sample_*.json | 单例生成、验证或修复证据；内容随阶段变化 |
| verification_cases/sample_*.json | 基线对独立C140候选的朴素验证证据 |
| binding.json | 固定数据、源码、权重、校准及上游结果身份，阻止错误续跑 |
| review.json | CPU保存预测重放结果；不是重新训练或重新推理成绩 |
| task_records/、task_record_audit.json | 基线逻辑调用位及输入审计，不是新增独立样本 |
| _cache/、cache/、generate_cache/、verify_cache/ | 精确请求推理缓存，不能当作新的独立实验或公开权重 |
保留原始分数有助于复算校准与消融；只看结果可先读CSV和summary。不要随意删除某个中间目录或修改binding，后续修复、重放和断点校验可能依赖它。

## 6. 来源清单、模型、日志与本地材料

### manifests中的证据

| 文件／目录 | 作用 |
| --- | --- |
| [manifests/models.json](../manifests/models.json)、[manifests/flan_models.json](../manifests/flan_models.json) | 原始模型revision、文件大小和校验值 |
| [manifests/dataset.json](../manifests/dataset.json) | 6×6固定数据文件、计数、SHA256与构造来源 |
| [manifests/data_audit.json](../manifests/data_audit.json)、[manifests/data_construction.json](../manifests/data_construction.json) | 独立样本、环境隔离、正负候选和构造审计 |
| [manifests/upstream_probe.json](../manifests/upstream_probe.json)、[manifests/phase2_checks.json](../manifests/phase2_checks.json) | 固定上游与严格执行器语义一致性证据 |
| [manifests/runtime_paths.json](../manifests/runtime_paths.json) | 资源的运行时路径记录，公开副本移除个人路径 |
| `manifests/mainline_imports.json`（独立运行生成） | 工作目录中已完成产物的显式来源迁移兼容清单；不代表训练更新 |
| [manifests/gpu_budget_total.json](../manifests/gpu_budget_total.json)、gpu_budget_total.lock | 累计GPU会话账本与并发写锁；不通过删除重置历史成本 |
| manifests/test_7x7/dataset.json | 7×7固定配方、10份JSONL、计数及文件哈希 |
| manifests/test_7x7/data_audit.json、official_checks.json | 7×7配额、环境隔离、新坐标覆盖及官方语义一致性检查 |
| manifests/test_7x7/software_checks.json | 软件检查的记录快照，最新检查以实际日志为准 |
| manifests/test_7x7/prepared/baseline/&lt;model&gt;.json | CPU准备时的基线权重、来源与分词长度核对 |
| manifests/test_7x7/prepared/improvement/&lt;geometry&gt;/&lt;model&gt;.json | 改进验证两网络、校准、尺寸协议与长度核对 |
| [manifests/test_7x7/metrics_refresh.json](../manifests/test_7x7/metrics_refresh.json) | 辅助坐标统计修正的文件哈希记录，无新增推理 |
公开副本还可能提供`manifests/result_archives.json`、`manifests/public_repository.json`和`results/release_checks.json`，分别记录压缩逐例哈希、发布文件清单和公开检查结果；这些由发布整理产生，不应与本地训练恢复清单混用。

### 本地资源与产物

| 路径模板 | 用途与边界 |
| --- | --- |
| models/{t5-base,t5-small,flan-t5-base,flan-t5-small}/ | 预训练模型、配置与分词器；不是微调权重，不进入Git |
| checkpoints/baseline/&lt;model&gt;/{generate,verify}/ | 分别训练的G/V组件，生成G同时供修复复用 |
| checkpoints/improvement_verify_multitask_pathwise/ | tracker及no_tracker两种改进验证网络 |
| 检查点内run.json、progress.json、completed.json、pilot_report.json | 运行配置、步数／暴露进度、完成证据和pilot成本 |
| 检查点内latest、_states/及模型文件 | 末次权重、优化器与随机状态等恢复资源；不上传 |
| logs/test_7x7/*.log及其他运行日志 | 标准输出、报错和运行过程，不是科学结果的唯一来源 |
| third_party/ppnl_upstream/ | 固定上游执行器代码，只用于资源及语义核对 |
| github_repository/*/ | 队友工作参考副本，不导入、不作为主线训练或测试输入 |
| archive/experiments_20261205/ | 归档方法、实现及产物，主线不从中导入 |
| .pytest_cache/、**/__pycache__/ | 自动产生的软件缓存，可以重建，不作为实验数据 |
## 7. tests逐文件说明

检查使用CPU小型网络、固定输入和保存结果，不启动正式训练或长时间模型推理。当前完整软件检查为242项。源码／协议改动应按影响范围复核；文档编辑无需重新运行正式实验。

| 测试文件 | 覆盖内容 |
| --- | --- |
| [tests/fixtures_tokenizer.py](../tests/fixtures_tokenizer.py) | 测试专用小型分词器，避免下载资源 |
| [tests/test_bfs.py](../tests/test_bfs.py) | 最短路、可达性与路径长度 |
| [tests/test_executor.py](../tests/test_executor.py) | 严格动作、边界、碰撞、终点与首次错误语义 |
| [tests/test_types.py](../tests/test_types.py) | 网格、坐标和错误类型约束 |
| [tests/test_data_schema.py](../tests/test_data_schema.py) | 环境／布局身份及序列化 |
| [tests/test_corruptions.py](../tests/test_corruptions.py) | 受控单错／双错编辑、反事实条件与复算 |
| [tests/test_metrics.py](../tests/test_metrics.py) | 生成、验证和修复指标及分母 |
| [tests/test_mainline.py](../tests/test_mainline.py) | 主线布局、包依赖方向和独立迁移包边界 |
| [tests/test_provenance.py](../tests/test_provenance.py) | 来源兼容登记和不匹配拒绝 |
| [tests/test_step_verifier.py](../tests/test_step_verifier.py) | 逐步神经验证模型、特征和诊断 |
| [tests/test_pathwise_study.py](../tests/test_pathwise_study.py) | 路径级目标、两网络、校准及消融流程 |
| [tests/test_repair_action_decoding_constraints.py](../tests/test_repair_action_decoding_constraints.py) | 动作语法和首动作约束 |
| [tests/test_repair_iterative_policy.py](../tests/test_repair_iterative_policy.py) | 保留／工作路径、候选选择、轮次与停止规则 |
| [tests/test_repair_iterative_predictor.py](../tests/test_repair_iterative_predictor.py) | 候选生成请求、预算和缓存 |
| [tests/test_transfer_7x7.py](../tests/test_transfer_7x7.py) | 尺寸接口、冻结参数、完整矩阵、分母、统计修正与保存重放 |
## 8. 按问题快速定位

| 想了解什么 | 推荐阅读顺序 |
| --- | --- |
| 项目做了什么 | README → pipeline_results → 方法文档 |
| 数据是否符合配额 | phase3 → configs/dataset.yaml → data/shared → manifests/data_audit.json |
| 生成基线如何训练 | phase4 → baseline/training.py → configs/baseline/training.yaml |
| 验证如何预测 | 验证方法文档 → pathwise_study → pathwise_tracker → tracker_components |
| 验证与执行器是否混用 | 特征／verification模块 → common/executor.py → 对应feedback分支 |
| 修复如何选候选 | 修复方法文档 → iterative_repair/policy.py → action_decoding/selection.py |
| 7×7修复是否复用6×6权重 | test_7x7/config.py、verifier.py、runtime.py → test_7x7.md第3–4节 |
| 怎样从零复现 | reproduce → create_run.py → 资源准备 → 各阶段CLI |
| 怎样追查一条失败 | summary／CSV确定分面 → cases/sample_id.json → 路线候选与full_trace |
| 哪些内容适合公开 | 代码、配置、固定输入、方法文档、CSV／JSON和压缩逐例；排除本地资源、恢复缓存、报告及私人环境信息 |

本文只解释目录，不改变运行、数据或保存预测。工作目录与发布目录分开维护；不能把工作目录的权重绑定直接套到重新训练的公开副本上。

公开副本不包含上述本地资源与恢复目录。逐例证据使用同级`cases.jsonl.gz`／`verification_cases.jsonl.gz`保存；可用`python scripts/review_published_results.py`核验，`python scripts/audit_release.py`核对发布清单。
