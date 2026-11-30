"""冻结原网络，仅以FP32平移最终分数，避免BF16头量化校准偏置。"""
from ..verify_multitask_calibrated.model import CalibratedNetwork
from ..verify_multitask_calibrated.calibration import apply


class FrozenCalibratedNetwork(CalibratedNetwork):
    def forward(self, **inputs):
        result = dict(self.network(**inputs))
        original = result['logits'].float()
        result['precalibration_logits'] = original
        result['logits'] = apply(original, self.biases)
        return result
