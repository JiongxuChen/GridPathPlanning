# 实验配置

当前对外方案均使用`_v3`后缀。baseline由experiment_v3.yaml、v3/training.yaml、baselines/models.yaml共同定义；四模型的预训练ID与revision一致受模型清单核验。

| 配方 | 当前用途 |
| --- | --- |
| verify_5level_v3.yaml | relation_set的关系文本、数值集合结构、三遍与无校准规则 |
| verify_4level_v3.yaml | 五等级前四配置的共享评价协议 |
| improvement_verify_multitask_v3.yaml | tracker×校准主线与默认消融 |
| verify_multitask_tracker_v3.yaml | 递推网络、坐标／空间监督及优化细节 |
| verify_multitask_calibrated_v3.yaml | 冻结分数的开发校准配方 |
| improvement_repair_first_action_v3.yaml | 首步禁向的单次生成预算 |
| improvement_repair_candidaterank_after_multitask_v3.yaml | multitask后grammar／hard三候选 |
| improvement_repair_candidaterank_after_relationset_v3.yaml | relation_set后相同三候选协议 |

没有版本后缀的少量文件是共用训练配方或相对兼容链接，不是额外研究方向。不要仅为改文件名而复制权重、修改内部方法ID或改变三遍预算。开发选模锁与校准参数由独立运行生成，不作为公开配置复制。
