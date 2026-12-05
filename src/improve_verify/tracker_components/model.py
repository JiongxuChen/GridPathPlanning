"""可学习动作位移递推；空间关系由神经头判断，无执行器/规则标签回填。"""
import torch
from torch import nn
from baseline.planning.model import StepVerifier


class Heads(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = getattr(config,'tracker_spatial_width',32)
        self.bound = getattr(config,'tracker_context_bound',.5)
        # 五种动作位移均从零学习，没有写入方向向量。
        self.transition = nn.Embedding(5,2)
        self.obstacle = nn.Sequential(nn.Linear(4,width),nn.Tanh(),nn.Linear(width,1))
        self.boundary = nn.Sequential(nn.Linear(1,width),nn.Tanh(),nn.Linear(width,1))
        self.goal = nn.Sequential(nn.Linear(4,width),nn.Tanh(),nn.Linear(width,2))
        self.token = nn.Embedding(5,1)
        self.continue_bias = nn.Parameter(torch.zeros(()))
        self.context = nn.Linear(config.d_model,6)
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.transition.weight)
        nn.init.zeros_(self.token.weight)
        nn.init.normal_(self.context.weight,std=.02)

    def forward(self, hidden, kinds, positions, action_ids, start, goal, obstacles, obstacle_mask):
        # 显式递推保持严格CUDA确定性；不使用CUDA cumsum backward。
        deltas = self.transition(action_ids).float()
        state, states = start.float(), []
        for step in range(kinds.shape[1]):
            move = ((kinds[:,step]==0)&(positions[:,step]>=0)).unsqueeze(-1)
            state = state + deltas[:,step]*move
            states.append(state)
        states = torch.stack(states,1)
        offsets = obstacles[:,None,:,:].float()-states[:,:,None,:]
        pair_logits = self.obstacle(torch.cat((offsets,offsets.abs()),-1)).squeeze(-1)
        collision = pair_logits.masked_fill(~obstacle_mask[:,None,:],-1e4).max(-1).values
        r,c = states.unbind(-1)
        side_logits = self.boundary(torch.stack((r,1-r,c,1-c),-1).unsqueeze(-1)).squeeze(-1)
        boundary = side_logits.max(-1).values
        goal_offset = goal[:,None,:].float()-states
        end = self.goal(torch.cat((goal_offset,goal_offset.abs()),-1))
        logits = torch.cat((self.continue_bias.expand_as(collision).unsqueeze(-1),
                            collision.unsqueeze(-1),boundary.unsqueeze(-1),
                            self.token(action_ids).float(),end),-1)
        # 文本残差有固定幅度，避免全局捷径覆盖逐步几何判断。
        logits = logits+self.bound*torch.tanh(self.context(hidden).float())
        classes = torch.arange(6,device=logits.device)
        allowed = torch.where(kinds.unsqueeze(-1)==1,classes>=4,classes<4)
        bins = torch.arange(-1,7,device=logits.device,dtype=torch.float32)
        coords = states*5
        return {'logits':logits.masked_fill(~allowed,-1e4),
                'row_logits':-2*(coords[:,:,0,None]-bins).square(),
                'col_logits':-2*(coords[:,:,1,None]-bins).square(),
                'states':coords,'obstacle_logits':pair_logits,'boundary_logits':boundary,'boundary_side_logits':side_logits}


class TrackerVerifier(StepVerifier):
    def __init__(self,config):
        super().__init__(config)
        config.tracker_spatial_width = getattr(config,'tracker_spatial_width',32)
        config.tracker_context_bound = getattr(config,'tracker_context_bound',.5)
        self.classifier = Heads(config)

    def forward(self,input_ids,attention_mask,positions,kinds,action_ids,start,goal,obstacles,obstacle_mask):
        hidden = self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        gathered = hidden.gather(1,positions.clamp_min(0).unsqueeze(-1).expand(-1,-1,hidden.shape[-1]))
        return self.classifier(self.dropout(gathered),kinds,positions,action_ids,start,goal,obstacles,obstacle_mask)
