"""同一条V记录内的诊断、状态和空间辅助监督，不增加训练记录或遍历。"""
import torch
import torch.nn.functional as F
from baseline.planning.model import path_loss
from improve_verify.coordinate_heads.objective import coordinate_loss
from baseline.common.inference import autocast_context
from improve_verify.tracker_components.features import collate


def binary_loss(logits,labels):
    # 每路径分别平衡正/负项，避免少量碰撞/越界被合法前缀淹没。
    paths=[]
    for p,y in zip(logits,labels,strict=True):
        parts=[]
        for value in (0,1):
            selected=y==value
            if bool(selected.any()): parts.append(F.binary_cross_entropy_with_logits(p[selected].float(),y[selected].float()))
        paths.append(torch.stack(parts).mean() if parts else p.float().sum()*0)
    return torch.stack(paths).mean()


def losses(output,labels,targets,cfg):
    primary=path_loss(output['logits'],labels)
    coordinate=coordinate_loss(output['row_logits'],output['col_logits'],targets['row_labels'],targets['col_labels'])
    obstacle=binary_loss(output['obstacle_logits'],targets['obstacle_labels'])
    boundary=binary_loss(output['boundary_side_logits'],targets['boundary_side_labels'])
    spatial=.5*(obstacle+boundary)
    total=primary+cfg['auxiliary_weight']*coordinate+cfg['spatial_auxiliary_weight']*spatial
    return total,{'diagnostic_loss':primary,'coordinate_loss':coordinate,'obstacle_loss':obstacle,'boundary_loss':boundary}


def structured_update(model,optimizer,scheduler,features,tokenizer,cfg):
    model.train();optimizer.zero_grad(set_to_none=True)
    device=next(model.parameters()).device
    inputs,labels,targets=collate(features,tokenizer.pad_token_id,device)
    with autocast_context(device,cfg['precision']): loss,parts=losses(model(**inputs),labels,targets,cfg)
    if not torch.isfinite(loss): raise FloatingPointError('递推多任务损失非有限')
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['max_grad_norm'],error_if_nonfinite=True)
    optimizer.step();scheduler.step()
    return {'loss':float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()},
            'auxiliary_weight':cfg['auxiliary_weight'],'grad_norm':float(norm),
            'learning_rate':scheduler.get_last_lr()[0]}
