"""两种生成策略，按任务固定选择器，不做开发选型。"""
METHOD='improvement_repair_candidaterank_after_relationset_v3'
SOURCE='improvement_verify_relation_set_v3'
STRATEGIES=('grammar','hard')
VARIANTS=STRATEGIES
FEEDBACK=('self','executor')
K=3


def selector_for(task):
    if task=='GENERATE':return 'model_keep'
    if task in ('REPAIR','VERIFY'):return 'model'
    raise ValueError('未知任务')
