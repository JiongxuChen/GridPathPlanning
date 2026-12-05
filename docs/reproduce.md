# 复现与公开证据使用

## 1. 环境与安装

推荐Python3.10，固定依赖为PyTorch2.5.1、Transformers4.40.1及requirements文件。正式训练需支持BF16且显存充足的CUDA设备；设备型号不限。以下在克隆后的仓库根目录执行：

```bash
conda create -n gridpath python=3.10 pip -y
conda activate gridpath
# 根据CUDA兼容性选择构建，以下以CUDA12.1为例。
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt safetensors==0.8.0
python -m pip install --no-deps --no-build-isolation -e .
```

脚本默认使用PATH中的conda和gridpath环境。可通过GRIDPATH_CONDA、GRIDPATH_ENV指定自己的路径及环境名；仓库不假设作者的主机、用户名或GPU型号。

## 2. 不用权重查阅与核验

```bash
python -m pytest -q
python scripts/review_published_results.py
python scripts/audit_release.py
```

软件测试使用CPU小型随机网络；结果核验只重放保存的神经预测，检查执行轨迹、原候选验证指标、修复候选与轮次决策，不加载预训练／微调权重，不启动神经推理。它不能证明已经重新训练出同样的权重。

results中的CSV／JSON保存全部指标及分母。逐例目录压缩为同级cases.jsonl.gz、verification_cases.jsonl.gz，单行即一条完整JSON记录；保留动作、模型预测、概率、反馈、候选及真实执行评分。manifests/result_archives.json给出压缩文件的记录数和SHA256。

例如读取测试集的一条基线记录：

```bash
python - <<'PYCASE'
import gzip,json
with gzip.open('results/baseline/t5_base/test_id/cases.jsonl.gz','rt') as stream:
    case=json.loads(next(stream))
print(json.dumps(case,ensure_ascii=False,indent=2))
PYCASE
```

[案例册](case_studies.md)给出具体sample_id、地图及修复前后逐步轨迹；链接指向相应压缩文件，可按sample_id查找。python scripts/analyze_cases.py支持压缩证据和普通运行目录。全流程对照见[pipeline_results.md](pipeline_results.md)，python scripts/summarize_pipeline.py可从保存的CSV重新汇总。

## 3. 创建干净的独立运行

已发表结果不是新训练的缓存。先创建仓库外新目录：

```bash
python scripts/create_run.py --output ../GridPathPlanning-run
cd ../GridPathPlanning-run
python -m pip install --no-deps --no-build-isolation -e .
```

该命令只复制源码、固定配方、文档和输入，不复制已发表结果、权重、校准锁、模型选择结果或已用会话成本。新运行使用自己的源码／数据／权重绑定；不要将发表的fingerprint或结果JSON改成新训练缓存。

## 4. 资源准备和数据

在独立目录中逐个下载固定模型。工具默认使用清单中的镜像，固定revision、文件大小与SHA256，不随main更新：

```bash
for model in t5_base t5_small flan_t5_base flan_t5_small; do
  python scripts/resources/fetch_pinned_models.py --model "$model"
done
python scripts/prepare_data.py
```

原始预训练模型下载到models；微调权重没有公开下载地址，下一步从预训练检查点训练。单目标6×6、G3000＋V1000及各G60＋C140的构造、事件和分母见[数据说明](phase3.md)。CPU数据构造不加载模型。

如需复核上游一致性，单独获取固定源码，不运行其顶层批处理：

```bash
git clone https://ghfast.top/https://github.com/MohamedAghzal/llms-as-path-planners.git third_party/ppnl_upstream
git -C third_party/ppnl_upstream checkout 5fd0376fc50ae9860bc986085165ebac5675fd44
python scripts/resources/inspect_upstream.py
python scripts/resources/check_phase2.py
```

## 5. 四模型基线

```bash
bash scripts/run_baseline.sh prepare --models all
bash scripts/run_baseline.sh train --models all
bash scripts/run_baseline.sh evaluate --models all
bash scripts/run_baseline.sh test --models all
```

--models t5_base或--models t5_base flan_t5_base可只运行指定模型。G3000、V1000各最多三遍，seed42、末遍latest；pilot计入训练预算。主要模型按开发结果选择，不使用测试成绩。配置与详细指标见[阶段四](phase4.md)。

## 6. 验证及修复改进

默认T5-base，先完成基线，再依次运行：

```bash
bash scripts/run_improvement_verify_multitask_pathwise.sh prepare --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh train --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh source-dev --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh calibrate --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh evaluate --models t5_base
bash scripts/run_improvement_verify_multitask_pathwise.sh test --models t5_base
bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh prepare --models t5_base
bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh evaluate --models t5_base
bash scripts/run_improvement_repair_iterative_after_multitask_pathwise.sh test --models t5_base
python scripts/summarize_pipeline.py
```

验证默认完整tracker×calibration的2×2；修复默认单轮三候选、单轮六候选、两轮各三候选，两反馈×两策略。--variants可选固定配置子集，--models保留其他模型接口；正式CUDA命令支持--device cuda:0 --min-free-gib 4。生成／修复不新增训练。详细架构、损失、校准及候选选择见[验证](improvement_verify_multitask_pathwise.md)、[修复](improvement_repair_iterative_after_multitask_pathwise.md)。

## 7. 结果与身份边界

运行完成后，baseline及两个改进脚本的review --split dev／test_id／test_ood可核对本次运行的完整权重与绑定；它们需要本次训练产物，与第2节无需权重的公开结果评分核验不同。普通运行会产生cases目录、恢复锁、权重与运行日志；公开版本压缩逐例，排除了这些本地恢复文件。

公开结果保留科学数值和历史fingerprint，但不包含本地源码迁移兼容清单，不能恢复原始训练身份。新运行从当前公开源码产生新身份。results/training_summary.json提供训练步数、暴露、pilot和累计会话时长摘要；成本含缓存和调度差异，不作硬件无关速度承诺。manifests/public_repository.json记录公开文件清单与SHA256。

## 8. 评价范围

仅使用当前冻结输入协议；每套200独立记录中无效80共享验证和修复，G派生任务不增加独立样本。单／双错的G60和有效C共用，不能累计为两个独立生成实验。测试已经查看，属于固定测试集评价；开发拟合、开发留出与测试成绩分开。结论限定稀疏短路径6×6和当前样本规模。


## 9. 7×7额外尺寸迁移测试

先完成前述6×6基线和改进验证的训练、开发校准，再在同一独立运行目录执行：

```bash
bash scripts/run_test_7x7.sh prepare
bash scripts/run_test_7x7.sh all --device cuda:0 --min-free-gib 4
bash scripts/run_test_7x7.sh summarize
bash scripts/run_test_7x7.sh review
```

不训练7×7模型、不重新拟合偏置。默认四模型基线、T5-base验证2×2和三种修复预算，共22组；选择模型、分区与显存参数见[test_7x7](test_7x7.md)。已发表的压缩证据使用`python scripts/review_published_results.py --methods test_7x7`核验，不需要权重。逐例辅助坐标已按每位置一次修正，主要指标未改动。7×7是额外评价，结论限定为冻结权重与静态尺寸接口适配下的部分迁移能力。
