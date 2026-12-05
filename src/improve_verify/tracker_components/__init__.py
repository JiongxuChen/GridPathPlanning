"""路径级验证网络的共用递推组件。"""
METHOD='improvement_verify_multitask_tracker_v3'
ABLATION='unused_internal_marker'
def method_for(value):
    if value in ('tracker',METHOD):return METHOD
    raise ValueError('主线只使用固定递推组件')
