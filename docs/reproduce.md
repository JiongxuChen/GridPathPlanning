# v3主线复现指南

## 1. 目标与环境

本指南覆盖四模型baseline v3，以及T5-base的五等级验证、多任务验证和三种反馈修复研究。通用入口只展示当前主线；各方法的网络、损失、输入边界和详细结果见专属文档。Python3.10、PyTorch2.5.1、Transformers4.40.1，安装步骤见[README](../README.md)。正式训练需要满足精度和显存要求的CUDA设备，型号不限。

## 2. 建立独立运行目录

在公开仓库根目录运行：

```bash
python scripts/create_run.py --output ../GridPathPlanning-run
cd ../GridPathPlanning-run
bash scripts/run_baseline_v3.sh resources
```

工具不复制已发表结果、权重、运行锁、校准参数或历史成本。resources只按固定revision下载并校验四个原始模型，不训练。模型键为t5_base、t5_small、flan_t5_base、flan_t5_small；命令均可用`--models t5_base flan_t5_base`指定子集。当前Part 2默认T5-base。

## 3. baseline v3：训练与完整评价

```bash
bash scripts/run_baseline_v3.sh prepare
bash scripts/run_baseline_v3.sh train
bash scripts/run_baseline_v3.sh evaluate
bash scripts/run_baseline_v3.sh test
```

prepare构造并审计数据、检查本地模型资源，不运行神经前向。train通过固定共享训练后端完成G3000、V1000，每个子集最多三遍，再冻结供v3使用的权重来源；不会重复训练两套生成器。evaluate使用G60＋C140开发评价并自动选模与CPU复核，test对单错／双错两个固定面板评价并复核。

共享后端的内部目录保留来源名称，属于实现依赖，不是本指南额外要求的一套历史评价。v3的所有主表和改进比较始终使用相同G60＋C140协议。训练细节、750／2250更新上限、固定第三遍末权重及结果见[阶段四v3](phase4_v3.md)。

## 4. 验证路线A：状态提示（5level）

以下两条验证路线地位相同，分别只依赖baseline，不依赖另一条验证路线。按研究目标选择一条或两条；修复对比则分别完成对应来源。

完成baseline后依次运行：

```bash
bash scripts/run_verify_5level_v3.sh prepare
bash scripts/run_verify_5level_v3.sh train
bash scripts/run_verify_5level_v3.sh evaluate
bash scripts/run_verify_5level_v3.sh test
```

默认T5-base、format／state／relation／rule_facts／relation_set五配置。可用`--levels relation_set`只运行集合融合；可用`--models`选择其他已完成自身基线的模型。每配置的V1000各最多三遍，已有完整权重只读复用，G不重训。分类、定位、类型、联合诊断及四种反馈修复全部评价；架构与信息边界见[五等级方法](improvement_verify_5level_v3.md)。

## 5. 多任务验证路线及消融

```bash
bash scripts/run_multitask_improvement_v3.sh prepare
bash scripts/run_multitask_improvement_v3.sh train
bash scripts/run_multitask_improvement_v3.sh source-dev
bash scripts/run_multitask_improvement_v3.sh calibrate
bash scripts/run_multitask_improvement_v3.sh evaluate
bash scripts/run_multitask_improvement_v3.sh test
```

默认main、no_tracker、no_calibration、no_tracker_no_calibration，形成tracker×校准2×2消融。`--variants main`可只复现主线。source-dev保存冻结网络开发预测；calibrate只依据开发记录拟合各自全局偏置，不使用测试标签。不同消融共享源网络时按源方法去重，不追加三遍。可选no_coordinate仍以方法文档中的实际完成状态为准。

## 6. 首步禁向与候选排序修复

先完成baseline及对应验证方法的开发、两测试评价，再运行：

```bash
bash scripts/run_repair_first_action_v3.sh prepare
bash scripts/run_repair_first_action_v3.sh evaluate
bash scripts/run_repair_first_action_v3.sh test
bash scripts/run_repair_candidaterank_after_multitask_v3.sh prepare
bash scripts/run_repair_candidaterank_after_multitask_v3.sh evaluate
bash scripts/run_repair_candidaterank_after_multitask_v3.sh test
bash scripts/run_repair_candidaterank_after_relationset_v3.sh prepare
bash scripts/run_repair_candidaterank_after_relationset_v3.sh evaluate
bash scripts/run_repair_candidaterank_after_relationset_v3.sh test
```

均不重训G/V。multitask后的候选排序读取首步禁向实验的冻结参照；relation_set路线只需要自身源评价，不依赖multitask已完成。两路线都固定beam3生成grammar／hard候选，G60使用model_keep、invalid80使用model，不按开发或测试搜索策略。

## 7. 数据蓝图、记录与资源

`data/specs`是确定性构造的冻结输入蓝图，共4000训练记录及200开发候选蓝图，不是额外训练预算。构造器复用其中的环境和参考路径，执行硬负例配额处理并构造当前评价面板；v3使用的最终开发／测试始终G60＋C140。详细字段及数量见[data/specs/README](../data/specs/README.md)。

原始模型固定ID、revision、大小及哈希见manifests/models.json与flan_models.json。微调权重没有公开下载地址，需按配方训练。上游语义审阅是可选准备步骤：将固定commit的llms-as-path-planners代码放到third_party/ppnl_upstream后运行inspect_upstream.py、check_phase2.py。完整执行器语义见[阶段二](phase2.md)。

## 8. 续跑与预算

相同命令按当前源码、数据、权重身份续跑；不借用其他方法或已发表结果作为缓存。身份不符时建立新的独立运行，不删除锁来伪装同一次实验。pilot计入训练上限，正式模型固定第三遍末；项目累计20 GPU-hours，不因命名或新目录而把同一研究的真实消耗归零。

新运行完成后，方法入口的review重放其完整运行身份；下面的公开证据检查无需权重，两者适用范围不同。不同设备耗时不作为公平速度比较。

## 9. 公开结果与无权重复核


### 内容

results保留每方法、模型、分区的完整summary.json和方法根目录CSV／JSON，以及逐例预测、模型反馈、概率和候选池的压缩证据。排除推理缓存、训练权重、优化器、终端日志和执行任务缓存。

### 指标文件

metrics记录路径成功／可行／最优与修复；verification记录原候选验证；by_error记录原错误分组；candidate_verification记录新候选V；pool_diagnostics记录候选数量、重复、成功覆盖及漏选。各方法具体列定义见对应文档，缺失文件表示该方法没有该种导出，不填造指标。

### 逐例压缩格式

原cases和verification_cases目录分别转为同级cases.jsonl.gz、verification_cases.jsonl.gz。每行是一条完整原始JSON记录，数值及sample_id保留。manifests/result_archives.json记录条数与压缩文件SHA256。标准gzip工具或Python gzip均可读取。

```python
import gzip, json
with gzip.open('results/improvement_repair_candidaterank_after_relationset_v3/t5_base/test_id/cases.jsonl.gz', 'rt') as f:
    case = json.loads(next(f))
print(case['sample_id'], case['outcomes'])
```

### 无权重复核

```bash
python scripts/review_published_results.py
# 仅复核一个方法
python scripts/review_published_results.py --methods improvement_repair_candidaterank_after_relationset_v3
```

脚本默认检查当前协议的公开结果，核验压缩证据哈希、记录数，以及全部原始与最终路径的执行轨迹、成功和可行评分；对独立验证记录重算真值及分类／首错指标；不加载权重、不调用GPU，不等同于重新产生神经预测或重新验证历史训练身份。复核器不覆盖已发表数据。

### 运行来源与公开化

原始报告的fingerprint用于历史来源追踪，公开化移除了已弃用的独立验证调度分支，并将路径与配置通用化；公开源码有自己的哈希。公开副本不包含原训练恢复状态，因此不运行需要原权重的历史binding检查来声称已复现训练。manifests/public_repository.json披露公开化范围与发布文件清单。

### 权重与预算

原始模型固定revision与哈希位于模型清单，可通过镜像下载。微调权重没有公开下载地址，必须按复现步骤生成。results/training_summary.json只记录轻量更新／暴露及累计成本摘要，不包含设备身份或作者环境。

### 独立复现

使用create_run.py复制通用代码、配方和输入蓝图，新运行的results与checkpoints从空状态开始。公开结果用于对照，不当作缓存或权重。完整顺序见[复现指南](reproduce.md)。

