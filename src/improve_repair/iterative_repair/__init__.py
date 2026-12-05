"""冻结pathwise完整验证器后的有限轮候选修复。"""
METHOD = 'improvement_repair_iterative_after_multitask_pathwise_v3'
SOURCE = 'improvement_verify_multitask_pathwise_v3'
VARIANTS = {'single3': (1, 3), 'single6': (1, 6), 'iterative3': (2, 3)}
STRATEGIES = ('grammar', 'hard')
FEEDBACK = ('self', 'executor')
