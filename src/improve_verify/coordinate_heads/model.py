"""T5编码器＋预测坐标的可微融合＋诊断头；没有几何执行规则。"""
import torch
from torch import nn
from baseline.planning.model import StepVerifier
from baseline.planning.protocol import TAGS


class Heads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.row = nn.Linear(width, 8)
        self.col = nn.Linear(width, 8)
        self.state_projection = nn.Linear(16, width, bias=False)
        self.status = nn.Linear(width, len(TAGS))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, hidden):
        row_logits, col_logits = self.row(hidden), self.col(hidden)
        probabilities = torch.cat((row_logits.float().softmax(-1), col_logits.float().softmax(-1)), -1)
        state = self.state_projection(probabilities.to(hidden.dtype))
        return {"logits": self.status(hidden + state), "row_logits": row_logits, "col_logits": col_logits}


class MultitaskVerifier(StepVerifier):
    def __init__(self, config):
        super().__init__(config)
        self.config.auxiliary_coordinate_classes = 8
        self.classifier = Heads(config.d_model)

    def forward(self, input_ids, attention_mask, positions, kinds):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        gathered = hidden.gather(1, positions.clamp_min(0).unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        output = self.classifier(self.dropout(gathered))
        classes = torch.arange(len(TAGS), device=hidden.device)
        allowed = torch.where(kinds.unsqueeze(-1) == 1, classes >= 4, classes < 4)
        output["logits"] = output["logits"].masked_fill(~allowed, -1e4)
        return output
