"""多任务验证主线与配对消融的统一入口；冻结后端保留训练身份。"""
from dataclasses import dataclass

METHOD = 'improvement_verify_multitask'


@dataclass(frozen=True)
class Variant:
    key: str
    backend: str
    source: str
    tracker: bool
    calibrated: bool
    coordinate_weight: float = .5

    @property
    def name(self):
        return METHOD if self.key == 'main' else METHOD + '_' + self.key


VARIANTS = (
    Variant('main', 'improvement_verify_multitask_calibrated_v3',
            'improvement_verify_multitask_tracker_v3', True, True),
    Variant('no_tracker', 'improvement_verify_multitask_no_tracker_calibrated_v3',
            'improvement_verify_multitask_no_tracker_v3', False, True),
    Variant('no_calibration', 'improvement_verify_multitask_zero_bias_v3',
            'improvement_verify_multitask_tracker_v3', True, False),
    Variant('no_tracker_no_calibration', 'improvement_verify_multitask_no_tracker_v3',
            'improvement_verify_multitask_no_tracker_v3', False, False),
    Variant('no_coordinate', 'improvement_verify_multitask_no_coordinate_calibrated_v3',
            'improvement_verify_multitask_tracker_no_coordinate_v3', True, True, 0.),
)
DEFAULT_VARIANTS = tuple(v.key for v in VARIANTS[:4])


def variant_for(value):
    for variant in VARIANTS:
        if value in (variant.key, variant.name, variant.backend):
            return variant
    raise ValueError('未知多任务验证配置：' + str(value))


def is_new(variant):
    return variant_for(variant).key in ('no_tracker', 'no_coordinate')
