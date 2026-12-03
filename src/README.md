# 代码结构

```text
src/gridpath/
  core/          执行器、BFS、数据类型、指标、通用训练／推理及逐步模型
  baseline/      当前基线、共享训练与数据辅助
  verification/  5level、multitask与multitask_pathwise验证路线
  repair/        首步禁向、候选排序及pathwise后有限轮修复
  layout.json    物理分组与稳定导入路径的单一映射
```

实现按职责分组；稳定公开导入仍使用`gridpath.executor`、`gridpath.metrics`等名称。包入口将分组目录加入自身模块搜索路径，所有内部相对导入保持一致，不要求使用者因文件搬迁改写现有API。源码身份构造通过统一路径解析找到实际文件，不伪造旧检查点身份。

## 验证路线

| 路线 | 分组内实现 |
| --- | --- |
| 状态提示验证（5level） | verify_set、verify_v3、verify_levels：输入程度、逐步头和集合融合 |
| 多任务验证（multitask） | multitask_study_v3、multitask_study、verify_multitask_tracker、verify_multitask_calibrated：状态监督、递推与开发校准 |

两者为同级研究，使用同一基线与评价面板。内部来源模块的名称不是额外主方法；共享代码只保留一份实体。

路径级多任务使用pathwise_study_v3与verify_multitask_pathwise_v3；独立坐标头共享coordinate_verifier中的监督和损失工具。所有当前方法只依赖baseline v3，公开源码不要求其他基线版本。
