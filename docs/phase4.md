# 阶段四：四模型生成、模型验证与反馈修复基线

## 1. 目标与范围

在相同冻结数据上比较T5-small/base和Flan-T5-small/base。生成G和朴素验证V独立微调，修复复用G；主要模型仅按开发结果选择，固定为T5-base。

## 2. 模型与训练配置

G3000、V1000，各子集最多三遍，seed42、batch4、BF16、AdamW、学习率1e-4、warmup12、weight decay0.01、梯度裁剪1。G2250更新／9000暴露，V750更新／3000暴露，pilot计入上限。固定第三遍末latest，无best搜索或性能门槛。T5与Flan的预训练revision分别固定，不视为相同检查点。

G输出四方向动作序列；V输出valid或invalid | step=N | reason=TYPE。greedy、beam1、不采样；输入上限512 token，G／V目标256／64，动作上限72；超长和接口失败保留，不清洗为正确输出。

## 3. 四路线与指标

模型V预测或执行器真实反馈分别接提示修复、前缀续写。提示让G生成整条新路径；前缀按所称首错保留动作，以机械位移终点为新起点续写。模型分支不以执行器纠正所称合法前缀，执行器分支单独标注。误判有效而跳过仍计入完整修复分母。

C140报分类准确率、Macro-F1、有效／无效F1、定位、类型、联合诊断、硬负例与每类错误；定位等分母无效80。G60报直接／修复后的成功、可行、最优、长度、修好原失败及破坏原有效。无效80共享四路线；G派生验证另报自然错误分母。每组最大820调用位，实际前向、缓存、跳过另计。

## 4. 执行顺序

```bash
bash scripts/run_baseline.sh prepare --models all
bash scripts/run_baseline.sh train --models all
bash scripts/run_baseline.sh evaluate --models all
bash scripts/run_baseline.sh test --models all
bash scripts/run_baseline.sh review --split dev --models all
bash scripts/run_baseline.sh review --split test_id --models all
bash scripts/run_baseline.sh review --split test_ood --models all
```

可用--models t5_base flan_t5_base指定一个或多个模型。资源获取见[阶段一](phase1.md)；空目录复现见[复现指南](reproduce.md)。已有完整冻结权重只读复用，不追加训练。正式任务由用户执行。

## 5. 实际结果

| 分区 | 模型 | G成功 | G可行 | G最优成功 | C Macro-F1 | C定位 | C联合 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 开发 | t5_base | 42/60 | 71.67% | 70.00% | 0.5657 | 16/80 | 16/80 |
| 开发 | t5_small | 8/60 | 53.33% | 13.33% | 0.5623 | 8/80 | 8/80 |
| 开发 | flan_t5_base | 0/60 | 26.67% | 0.00% | 0.5657 | 8/80 | 8/80 |
| 开发 | flan_t5_small | 11/60 | 46.67% | 18.33% | 0.5780 | 16/80 | 16/80 |
| 单错测试 | t5_base | 47/60 | 80.00% | 78.33% | 0.5623 | 17/80 | 17/80 |
| 单错测试 | t5_small | 9/60 | 61.67% | 15.00% | 0.5528 | 6/80 | 6/80 |
| 单错测试 | flan_t5_base | 0/60 | 40.00% | 0.00% | 0.5597 | 6/80 | 6/80 |
| 单错测试 | flan_t5_small | 10/60 | 55.00% | 16.67% | 0.5689 | 15/80 | 14/80 |
| 双错测试 | t5_base | 47/60 | 80.00% | 78.33% | 0.6680 | 16/80 | 16/80 |
| 双错测试 | t5_small | 9/60 | 61.67% | 15.00% | 0.6680 | 16/80 | 10/80 |
| 双错测试 | flan_t5_base | 0/60 | 40.00% | 0.00% | 0.6550 | 17/80 | 10/80 |
| 双错测试 | flan_t5_small | 10/60 | 55.00% | 16.67% | 0.6712 | 18/80 | 13/80 |


T5-base开发直接生成42/60，测试47/60；朴素V的空间诊断薄弱。四模型均完整报告，不把当前小配置的低分解释为模型架构的充分调优上限。测试不选模或参数。

### 主要模型的开发集选择

以开发G成功率为首要排序条件，其后依次为V Macro-F1、首次定位、最佳self修复及固定模型顺序。T5-base开发42/60，高于另外三模型的8/60、0/60、11/60，因此首项即确定主要模型；不因某个模型验证F1略高或测试排名而改选。选模证据为configs/baseline/primary_model.json。

T5-base的基线四路线与完整改进框架的端到端、验证及C80修复结果，统一列在[全流程结果对照](pipeline_results.md)。整体框架比较同时改变了V和修复推理；不能把全流程差距解释为仅替换V的因果效果。

## 6. 资源记录

结果位于results/baseline，权重位于checkpoints/baseline。训练状态、pilot、评价performance和全项目GPU账本分别记录；不同设备耗时和含缓存会话不作纯吞吐对照。目录迁移不重置实际成本。

## 7. 局限

受控候选与自然G的错误分布不同；验证正确不保证G能修好，修复成功也不反推诊断正确。可行性与成功率、全体最优成功与成功条件最优率分别报告。模型输出来自保存的真实运行。公开副本提供科学预测与校验清单，不包含本地恢复身份；重新训练建立独立运行来源。

## 8. 后续入口

固定主要模型后进行[pathwise验证](improvement_verify_multitask_pathwise.md)和[对应迭代修复](improvement_repair_iterative_after_multitask_pathwise.md)。案例见[真实轨迹](case_studies.md)。
