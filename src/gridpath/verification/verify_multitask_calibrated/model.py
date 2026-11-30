"""只平移模型已有logits，完整保留T5文本残差；不计算几何事实。"""
from torch import nn
from .calibration import apply


class CalibratedNetwork(nn.Module):
    def __init__(self,network,biases):
        super().__init__()
        if len(biases)!=4:raise ValueError('四个偏置')
        self.network=network.requires_grad_(False)
        self.biases=tuple(float(b) for b in biases)

    @property
    def classifier(self):return self.network.classifier

    def forward(self,**inputs):
        result=dict(self.network(**inputs));original=result['logits']
        result['precalibration_logits']=original
        result['logits']=apply(original,self.biases)
        return result
