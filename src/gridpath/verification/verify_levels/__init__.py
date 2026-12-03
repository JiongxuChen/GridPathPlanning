"""四等级状态跟踪对照；独立于既有实验的运行身份。"""

LEVELS = {
    "format": (1, "格式整理", "improvement_verify_format_v3"),
    "state": (2, "状态辅助", "improvement_verify_state_v3"),
    "relation": (3, "关系辅助", "improvement_verify_relation_v3"),
    "rule_facts": (4, "规则事实辅助", "improvement_verify_rule_facts_v3"),
}
METHODS = tuple(value[2] for value in LEVELS.values())


def level_for(method):
    for key, (number, title, name) in LEVELS.items():
        if method in (key, name):
            return key, number, title, name
    raise ValueError("未知状态跟踪等级：" + str(method))
