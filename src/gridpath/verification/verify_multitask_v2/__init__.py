"""同记录内学习空间状态与诊断，不向推理输入注入程序状态。"""
METHOD = "improvement_verify_multitask"
ABLATION = METHOD + "_no_aux"
VARIANTS = {"multitask": METHOD, "no_aux": ABLATION}


def method_for(value):
    if value in VARIANTS:
        return VARIANTS[value]
    if value in VARIANTS.values():
        return value
    raise ValueError(f"未知多任务方法：{value}")
