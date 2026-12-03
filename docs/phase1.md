# 阶段一：环境、固定模型与上游资源

## 1. 目标与范围

固定软件依赖、四模型检查点与上游规划语义，提供可重复下载和校验入口。本阶段不训练模型，也不将设备检查作为方法性能证据。

## 2. 固定配置

Python3.10、PyTorch2.5.1、Transformers4.40.1，seed42。正式实验使用BF16和CUDA；设备型号不限，须满足精度与显存要求。依赖见requirements.txt、requirements-lock.txt；Conda使用PATH中的conda。

| 模型 | 预训练ID | 固定revision |
| --- | --- | --- |
| T5-small | google-t5/t5-small | df1b051c49625cf57a3d0d8d3863ed4d13564fe4 |
| T5-base | google-t5/t5-base | a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1 |
| Flan-T5-small | google/flan-t5-small | 0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab |
| Flan-T5-base | google/flan-t5-base | 7bcac572ce56db69c1ea7c8af255c5d7c9672fc2 |

## 3. 资源与身份

manifests/models.json及flan_models.json记录文件大小与SHA256；configs/baselines/models.yaml记录模型键。下载固定revision，不跟随main。上游语义参考MohamedAghzal/llms-as-path-planners，固定commit为5fd0376fc50ae9860bc986085165ebac5675fd44。上游代码与模型均不随仓库复制。

## 4. 执行顺序

按[复现指南](reproduce.md)创建独立目录和环境，然后运行`bash scripts/run_baseline_v3.sh resources`下载并核验四个原始模型。默认使用配置中的镜像地址，允许下载工具按文件续传；下载不会训练模型。

如需上游一致性审阅，可克隆固定代码到third_party/ppnl_upstream并核对commit，再运行scripts/resources/inspect_upstream.py。资源下载完成后，baseline的prepare检查文件哈希和分词长度；模型加载与CUDA实际兼容性由正式训练入口检查。

## 5. 检查内容

检查依赖版本、分词器、固定模型文件哈希、模型输出接口和上游语义。T5与Flan初始化不同，四模型在所有基线命令中平等使用。历史硬件、用户环境路径和环境转储不属于复现输入。

## 6. 边界

下载的原始权重不能代替微调权重。本项目没有公开微调权重下载地址；需按各方法配方训练。不同硬件耗时不可直接作为方法速度提升，数值精度与确定性设置保持一致。

## 7. 下一阶段

[阶段二](phase2.md)定义严格执行器和BFS，再按阶段三构造数据、按阶段四训练与评价。软件测试、数据审计和正式模型性能分别记录。


公开文件布局：逐例cases／verification_cases以同级JSONL.GZ保存，原权重、推理缓存、运行绑定及恢复锁不公开。本文出现的运行产出路径描述的是独立复现后的布局；查阅已发表证据请见[结果说明](reproduce.md)，从零顺序见[复现指南](reproduce.md)。
