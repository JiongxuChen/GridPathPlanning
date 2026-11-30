"""冻结T5/空间头，仅在开发集校准四个全局类别偏置。"""
METHOD='improvement_verify_multitask_calibrated_v3'
ABLATION='improvement_verify_multitask_zero_bias_v3'
SOURCE='improvement_verify_multitask_tracker_v3'
VARIANTS={'calibrated':METHOD,'zero_bias':ABLATION}


def method_for(value):
    if value in VARIANTS:return VARIANTS[value]
    if value in VARIANTS.values():return value
    raise ValueError(f'未知校准方法：{value}')
