"""神经选择器不读取执行器结果；覆盖统计由外层离线评分。"""
import math
from baseline.common.metrics import parse_verification_label


def valid_score(prediction):
    if prediction['prediction']['failure'] is not None:return None
    rows=prediction['detail'].get('probabilities',[])
    if not rows:return None
    scores=[row[0] for row in rows[:-1]]+[rows[-1][4]]
    if any(not math.isfinite(x) or not 0<=x<=1 for x in scores):raise ValueError('复核概率非法')
    # 最弱动作/END的valid证据，不用真实标签，不按长度累乘。
    return min(scores)


def predicted_valid(value):
    label=parse_verification_label(value['effective_label'])
    return value['prediction']['failure'] is None and label is not None and label.valid


def choose(candidates,original_verification,keep_original):
    # candidates只包含预测、神经复核和索引；不得传入真值评分。
    if any('scoring' in c or 'success' in c for c in candidates):raise ValueError('模型选择器不得读真值')
    eligible=[c for c in candidates if c['prediction']['failure'] is None and valid_score(c['verification']) is not None]
    if not eligible:return None
    if keep_original:
        score=valid_score(original_verification)
        if score is None:return None
        eligible=[c for c in eligible if predicted_valid(c['verification']) and valid_score(c['verification'])>score]
        if not eligible:return None
    return max(eligible,key=lambda c:(predicted_valid(c['verification']),valid_score(c['verification']),-c['index']))['index']
