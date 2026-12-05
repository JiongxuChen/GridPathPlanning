"""冻结6×6网络的尺寸适配；只输入公开网格尺寸，不计算真实路径状态。"""
from dataclasses import asdict
from copy import deepcopy
import time
import torch
from baseline.common.format_prompt import render
from baseline.common.inference import Prediction, autocast_context
from baseline.common.training_config import digest, read_json, write_json
from baseline.planning.protocol import ACTION_MARKER, END_MARKER, TAGS, actions_of, aggregate
from baseline.planning.model import collate as text_collate
from improve_verify.tracker_components.features import collate as tracker_collate, ACTIONS
from improve_verify.tracker_components.model import TrackerVerifier
from improve_verify.pathwise_tracker import calibration

GEOMETRIES=('size_aware','fixed6_boundary')

class TransferTrackerVerifier(TrackerVerifier):
    """参数名称和形状不变；训练坐标单位1/5与学习位移保持不变。"""
    transfer_geometry='size_aware'
    def forward(self, input_ids, attention_mask, positions, kinds, action_ids, start, goal,
                obstacles, obstacle_mask, grid_extent):
        output=super().forward(input_ids,attention_mask,positions,kinds,action_ids,start,goal,obstacles,obstacle_mask)
        if self.transfer_geometry=='fixed6_boundary' or bool(torch.all(grid_extent==5)):
            return output
        if self.transfer_geometry!='size_aware':raise ValueError('未知尺寸适配')
        state=output['states'].float()/5
        r,c=state.unbind(-1)
        upper=grid_extent.float()/5
        sides=torch.stack((r,upper[:,0,None]-r,c,upper[:,1,None]-c),-1)
        side_logits=self.classifier.boundary(sides.unsqueeze(-1)).squeeze(-1)
        boundary=side_logits.max(-1).values
        correction=boundary.float()-output['boundary_logits'].float()
        logits=output['logits'].clone()
        logits[:,:,2]=logits[:,:,2]+torch.where((kinds==0)&(positions>=0),correction,torch.zeros_like(correction))
        return {**output,'logits':logits,'boundary_logits':boundary,'boundary_side_logits':side_logits}

def feature(tokenizer,grid,candidate,limit):
    if (grid.rows,grid.cols) not in ((6,6),(7,7)):raise ValueError('只接受6×6等价检查或7×7迁移')
    actions=actions_of(candidate);ids=tokenizer(render(grid,actions),truncation=False)['input_ids']
    if len(ids)>limit:raise ValueError('输入超长，禁止截断')
    marker,end=(tokenizer.convert_tokens_to_ids(t) for t in (ACTION_MARKER,END_MARKER))
    positions=[i for i,t in enumerate(ids) if t in (marker,end)]
    if len(positions)!=len(actions)+1 or ids[positions[-1]]!=end:raise ValueError('动作标记或END不完整')
    return {'input_ids':ids,'positions':positions,'kinds':[0]*len(actions)+[1],
            'action_ids':[ACTIONS.index(a) if a in ACTIONS[:4] else 4 for a in actions]+[4],
            'start':list(grid.start),'goal':list(grid.goal),'obstacles':[list(p) for p in sorted(grid.obstacles)],
            'extent':[grid.rows-1,grid.cols-1]}

class Verifier:
    def __init__(self,model,tokenizer,cfg,network='tracker',geometry='size_aware',biases=None,
                 identity=None,budget=None,cache=None):
        if geometry not in GEOMETRIES or network not in ('tracker','no_tracker'):raise ValueError('未知适配')
        self.model,self.tokenizer,self.cfg=model,tokenizer,cfg
        self.network,self.geometry,self.biases=network,geometry,list(biases or [0.]*4)
        self.identity,self.budget,self.cache=identity,budget,cache
        self.device=next(model.parameters()).device;self.calls=self.hits=0;self.seconds=0.
        if network=='tracker':self.model.transfer_geometry=geometry
    def __call__(self,grid,candidate):
        actions=actions_of(candidate)
        key=digest({'identity':self.identity,'geometry':self.geometry,'network':self.network,'biases':self.biases,
                    'size':[grid.rows,grid.cols],'start':grid.start,'goal':grid.goal,'obstacles':sorted(grid.obstacles),'candidate':actions})
        path=self.cache/(key+'.json') if self.cache is not None else None
        if path is not None and path.exists():
            saved=read_json(path)
            if saved['key']!=key:raise ValueError('迁移验证缓存身份不符')
            self.hits+=1;return Prediction(**saved['prediction']),saved['detail']
        if self.budget:self.budget.check(reserve_seconds=30)
        try:
            if len(actions)>self.cfg['max_plan_actions']:raise ValueError('动作超长')
            f=feature(self.tokenizer,grid,actions,self.cfg['verify_source_tokens'])
        except ValueError as exc:
            return Prediction('',0,'verifier_source_limit_or_marker'),{'failure':str(exc),'tags':[],'executor_used':False,'geometry':self.geometry}
        if self.network=='tracker':
            inputs,_,_=tracker_collate([f],self.tokenizer.pad_token_id,self.device)
            inputs['grid_extent']=torch.tensor([f['extent']],device=self.device,dtype=torch.float32)
        else:inputs,_=text_collate([f],self.tokenizer.pad_token_id,self.device)
        self.model.eval()
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        begin=time.perf_counter()
        with torch.inference_mode(),autocast_context(self.device,self.cfg['precision']):
            output=self.model(**inputs)
            if any(not torch.isfinite(v).all() for v in output.values()):raise FloatingPointError('迁移预测非有限')
            probabilities=output['logits'][0].float().softmax(-1).cpu().tolist()
            tags,text=calibration.decode(probabilities,self.biases)
            detail={'tags':tags,'tag_names':[TAGS[t] for t in tags],
                    'probabilities':calibration.calibrated_probabilities(probabilities,self.biases) if any(self.biases) else probabilities,
                    'raw_probabilities':probabilities,'calibration_biases':self.biases,'calibration_fit_split':'6x6_dev',
                    'coordinate_predictions':torch.stack((output['row_logits'][0].argmax(-1)-1,output['col_logits'][0].argmax(-1)-1),-1).cpu().tolist(),
                    'row_probabilities':output['row_logits'][0].float().softmax(-1).cpu().tolist(),
                    'col_probabilities':output['col_logits'][0].float().softmax(-1).cpu().tolist(),
                    'input_tokens':len(f['input_ids']),'geometry':self.geometry,'tracker':self.network=='tracker',
                    'training_coordinate_scale':5,'grid_extent':f['extent'],'computed_state_in_input':False,'executor_used':False,
                    'feedback_source':'frozen_6x6_pathwise_on_7x7','auxiliary_coordinate_bins':list(range(-1,7))}
            if self.network=='tracker':
                detail.update(continuous_coordinate_predictions=output['states'][0].float().cpu().tolist(),
                    obstacle_match_probabilities=output['obstacle_logits'][0].float().sigmoid().cpu().tolist(),
                    boundary_probabilities=output['boundary_logits'][0].float().sigmoid().cpu().tolist(),
                    boundary_side_probabilities=output['boundary_side_logits'][0].float().sigmoid().cpu().tolist(),
                    learned_displacement_vectors=(self.model.classifier.transition.weight.detach().float()*5).cpu().tolist())
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        self.seconds+=time.perf_counter()-begin;self.calls+=1;pred=Prediction(text,0)
        if path is not None:write_json(path,{'key':key,'prediction':asdict(pred),'detail':detail})
        return pred,detail

def decode_saved(saved,biases):
    result=deepcopy(saved)
    if result['prediction']['failure'] is not None:return result
    raw=result['detail']['raw_probabilities'];tags,text=calibration.decode(raw,biases)
    result['prediction']=asdict(Prediction(text,0))
    result['detail'].update(tags=tags,tag_names=[TAGS[t] for t in tags],calibration_biases=list(biases),
        probabilities=calibration.calibrated_probabilities(raw,biases) if any(biases) else raw)
    return result
