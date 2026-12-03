"""独立的路径诊断损失改进；复用原四偏置校准。"""

METHOD = 'improvement_verify_multitask_pathwise_v3'
TRAINING = METHOD + '_training'
VARIANTS = {
    'original_local': ('original', 'local'),
    'balanced_local': ('balanced', 'local'),
}
SPLITS = ('dev', 'test_id', 'test_ood')

