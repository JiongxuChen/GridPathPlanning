# 可复现性清单

| 清单 | 内容 |
| --- | --- |
| models.json、flan_models.json | 四个原始模型的固定revision、文件大小、SHA256与下载端点 |
| dataset_v3.json、data_audit_v3.json | 当前G60＋C140及训练记录的来源与审计 |
| dataset_v2.json等共享清单 | 构造器内部使用的训练／候选来源，不是当前主表 |
| result_archives.json | 压缩逐例证据路径、条数和SHA256 |
| runtime_aliases.json | 单一运行兼容路径映射，不存储重复权重 |
| public_repository.json | 公开内容范围及所有文件的校验清单 |

新运行创建自己的数据、权重、校准和预算清单。原报告的fingerprint只作原实验来源信息；公开化后的源码有自己的身份，不能声称二者完全相同。无权重复核核对的是已保存预测和执行评分，不重新产生模型预测。
