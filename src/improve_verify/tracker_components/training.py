"""更新暴露计数与原子开发诊断。"""
from baseline.common.training_config import read_json,write_json

def state_check(state,progress,cfg,count):
    step,consumed=state['global_step'],state['consumed_examples']
    if consumed!=step*4 or step>cfg['max_updates'] or consumed>3*count or any(s not in cfg['evaluate_steps'] or s>step for s in state['evaluated_steps']):
        raise ValueError('训练暴露或更新超出三遍上限')
    if progress!={'reserved_examples':consumed,'completed_updates':step}:raise RuntimeError('存在未提交暴露，拒绝自动重放；请保留现场核查')

def evaluate_pending(directory,network,tok,dev,cfg,resource,state,binding,checkpoint):
    step=state['global_step']
    if step not in cfg['evaluate_steps']:return
    path=directory/f'evaluations/step_{step:04d}.json'
    if path.exists():
        saved=read_json(path)
        if saved['fingerprint']!=binding['fingerprint'] or saved['step']!=step:raise ValueError('开发诊断来源或更新步不符')
        if step in state['evaluated_steps']:return
    else:
        from improve_verify.tracker_components.diagnostics import evaluate_dev
        report=evaluate_dev(network,tok,dev,cfg,resource)
        write_json(path,{'fingerprint':binding['fingerprint'],'step':step,**report})
    # 报告原子落盘后才标记完成；兼容有完成标记但报告写入失败的中断现场。
    if step not in state['evaluated_steps']:state['evaluated_steps'].append(step)
    checkpoint(['latest'])
