"""朴素序列到序列验证；不使用逐步结构化改进或执行器预测。"""
from ..experiments.verifiers import PlainVerifier
from ..task_prompts import render_verification


def prompt(method,grid,candidate):
    if method!='v3':raise ValueError('只接受baseline v3')
    return render_verification(grid,candidate)


def validate(method,candidate,prediction,detail):
    if method!='v3':raise ValueError('只接受baseline v3')
    if prediction.failure is not None:return
    if (detail.get('executor_used') is not False or detail.get('verifier_kind')!='plain_seq2seq'
            or detail.get('raw_output')!=prediction.text):raise ValueError('朴素验证必须是模型原始预测')
