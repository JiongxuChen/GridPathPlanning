"""固定训练配方与末遍权重，执行G60+C140评价。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    key: str
    family: str
    name: str
    source: str
    title: str
    level: int = 0


METHODS = (
    Method('format','4level','improvement_verify_format_v3','improvement_verify_format_v3','格式整理',1),
    Method('state','4level','improvement_verify_state_v3','improvement_verify_state_v3','状态辅助',2),
    Method('relation','4level','improvement_verify_relation_v3','improvement_verify_relation_v3','关系辅助',3),
    Method('rule_facts','4level','improvement_verify_rule_facts_v3','improvement_verify_rule_facts_v3','规则事实辅助',4),
    Method('multitask','multitask','improvement_verify_multitask_no_tracker_v3','improvement_verify_multitask_no_tracker_v3','坐标多任务'),
    Method('no_aux','multitask','improvement_verify_multitask_no_aux_v3','improvement_verify_multitask_no_aux_v3','无坐标辅助监督'),
)


def method_for(value):
    for method in METHODS:
        if value in (method.key,method.name):return method
    raise ValueError('未知v3验证改进：'+str(value))


def family_methods(family):
    if family not in ('4level','multitask'):raise ValueError('未知方法族')
    return [method for method in METHODS if method.family==family]
