"""独立pathwise方法：tracker × calibration的完整2×2消融。"""
from dataclasses import dataclass

METHOD = 'improvement_verify_multitask_pathwise_v3'
SPLITS = ('dev', 'test_id', 'test_ood')


@dataclass(frozen=True)
class Variant:
    tracker: bool
    calibrated: bool

    @property
    def network(self):
        return 'tracker' if self.tracker else 'no_tracker'


VARIANTS = {
    'main': Variant(True, True),
    'no_tracker': Variant(False, True),
    'no_calibration': Variant(True, False),
    'no_tracker_no_calibration': Variant(False, False),
}
