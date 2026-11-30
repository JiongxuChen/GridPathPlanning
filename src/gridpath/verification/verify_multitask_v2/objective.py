"""恢复路径内均衡诊断损失；同记录坐标辅助按路径平均，不放大长前缀。"""
import torch
import torch.nn.functional as F
from ..planning.model import path_loss as diagnostic_loss, collate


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


def losses(output, labels, row_labels, col_labels, auxiliary_weight):
    primary = diagnostic_loss(output["logits"], labels)
    auxiliary = coordinate_loss(output["row_logits"], output["col_logits"], row_labels, col_labels)
    return primary + auxiliary_weight * auxiliary, primary, auxiliary


def structured_update(model, optimizer, scheduler, features, tokenizer, cfg):
    from ..inference import autocast_context
    model.train()
    optimizer.zero_grad(set_to_none=True)
    device = next(model.parameters()).device
    inputs, labels = collate(features, tokenizer.pad_token_id, device)
    rows, cols = torch.full_like(labels, -100), torch.full_like(labels, -100)
    for i, feature in enumerate(features):
        q = len(feature["positions"])
        rows[i, :q] = torch.tensor(feature["row_labels"], device=device)
        cols[i, :q] = torch.tensor(feature["col_labels"], device=device)
    with autocast_context(device, cfg["precision"]):
        loss, primary, auxiliary = losses(model(**inputs), labels, rows, cols, cfg["auxiliary_weight"])
    if not torch.isfinite(loss):
        raise FloatingPointError("多任务训练损失非有限")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    return {"loss": float(loss.detach()), "diagnostic_loss": float(primary.detach()),
            "coordinate_loss": float(auxiliary.detach()), "auxiliary_weight": cfg["auxiliary_weight"],
            "grad_norm": float(norm), "learning_rate": scheduler.get_last_lr()[0]}
