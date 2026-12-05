"""同记录坐标辅助监督。"""
import torch
import torch.nn.functional as F

def coordinate_loss(row_logits, col_logits, row_labels, col_labels):
    values = []
    for rs, cs, rl, cl in zip(row_logits, col_logits, row_labels, col_labels, strict=True):
        if not torch.equal(rl != -100, cl != -100):
            raise ValueError("行列监督屏蔽不一致")
        mask = rl != -100
        if bool(mask.any()):
            values.append(.5 * (F.cross_entropy(rs[mask].float(), rl[mask])
                                + F.cross_entropy(cs[mask].float(), cl[mask])))
        else:
            # 空路径/首个未知词：零损失仍在图中，避免空均值NaN。
            values.append((rs.float().sum() + cs.float().sum()) * 0)
    return torch.stack(values).mean()
