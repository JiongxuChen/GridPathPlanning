"""路径级递推网络的固定结构配置。"""
from baseline import config as baseline
from baseline.data import ROOT
from improve_verify.tracker_components import METHOD,ABLATION,method_for
import yaml
RECIPE=ROOT/'configs/tracker.yaml'


def config_for(method,model,role='verify'):
    method=method_for(method)
    if role!='verify':raise ValueError('本方法只训练验证器，G/修复只读复用当前基线')
    recipe=yaml.safe_load(RECIPE.read_text())
    expected={'version':'gridpath.verify_multitask_tracker.v3.1','primary_model':'t5_base','stage':'Part 2','baseline':'v3',
        'verifier':'learned_displacement_and_neural_spatial_heads','representation':'raw_grid_numbered_actions_and_typed_input_copies',
        'auxiliary_weight':.5,'spatial_auxiliary_weight':.5,'transition_learning_rate':.01,'coordinate_classes':8,
        'grid_side':6,'spatial_width':32,'context_residual_bound':.5,'decoder':'local_greedy',
        'checkpoint_policy':'fixed_final_epoch_latest'}
    if recipe!=expected:raise ValueError('方法预先固定，禁止按测试结果修改超参')
    return {**baseline.config_for('v3',model,role),**recipe,'method':method,'structured':True,
            'auxiliary_weight':0. if method==ABLATION else .5,
            'run_directory':f'checkpoints/{method}/{model}/verify'}
