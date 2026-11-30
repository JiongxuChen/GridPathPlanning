"""可学习位移递推与空间辅助任务；独立于现有方法的实验身份。"""
METHOD = 'improvement_verify_multitask_tracker_v3'
ABLATION = 'improvement_verify_multitask_tracker_no_coordinate_v3'
VARIANTS = {'tracker': METHOD, 'no_coordinate': ABLATION}


def method_for(value):
    if value in VARIANTS: return VARIANTS[value]
    if value in VARIANTS.values(): return value
    raise ValueError(f'未知递推多任务方法：{value}')
