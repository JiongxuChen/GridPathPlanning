"""首错反馈引导的首步禁向；独立实验，不修改冻结的验证和基线实现。"""
METHOD = 'improvement_repair_first_action'
SOURCE = 'improvement_verify_multitask_calibrated_v3'
VARIANTS = ('prompt', 'prefix', 'grammar', 'avoid')
FEEDBACK = ('self', 'executor')
