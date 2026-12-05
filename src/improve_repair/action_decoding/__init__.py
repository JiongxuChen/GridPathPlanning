"""动作语法、前缀构造与神经排序工具。"""
def selector_for(task):
    if task=="GENERATE":return "model_keep"
    if task=="VERIFY":return "model"
    raise ValueError("未知任务")
