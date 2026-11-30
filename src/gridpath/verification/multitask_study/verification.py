"""统一新消融的神经预测；无tracker时不构造状态或数值几何通道。"""
from dataclasses import asdict
import torch
from ..training_config import digest, read_json, write_json
from ..inference import Prediction, autocast_context
from ..planning import protocol
from ..verify_levels.representation import render


class Verifier:
    def __init__(self, model, tokenizer, cfg, budget=None, cache=None):
        self.model, self.tokenizer, self.cfg, self.budget, self.cache = model, tokenizer, cfg, budget, cache
        self.device = next(model.parameters()).device
        self.calls = self.hits = 0

    def __call__(self, grid, candidate):
        actions = protocol.actions_of(candidate)
        key = digest({'method': self.cfg['method'], 'grid': [grid.rows, grid.cols, grid.start,
            grid.goal, sorted(grid.obstacles)], 'actions': actions})
        path = self.cache / (key + '.json') if self.cache else None
        if path and path.exists():
            saved = read_json(path)
            if saved['key'] != key:
                raise ValueError('验证缓存身份不符')
            self.hits += 1
            return Prediction(**saved['prediction']), saved['detail']
        if self.budget:
            self.budget.check(reserve_seconds=30)
        try:
            if (grid.rows, grid.cols) != (6, 6) or len(actions) > self.cfg['max_plan_actions']:
                raise ValueError('6×6／动作数协议不符')
            if self.cfg['tracker']:
                from ..verify_multitask_tracker.features import feature, collate
                f = feature(self.tokenizer, grid, actions, self.cfg['verify_source_tokens'])
                inputs, _, _ = collate([f], self.tokenizer.pad_token_id, self.device)
            else:
                from ..planning.model import collate
                # 显式传入同样的格式整理文本，不使用程序执行轨迹。
                original_render = protocol.render
                try:
                    protocol.render = lambda grid, candidate: render(grid, candidate, 'format')
                    f = protocol.feature(self.tokenizer, grid, actions, self.cfg['verify_source_tokens'])
                finally:
                    protocol.render = original_render
                inputs, _ = collate([f], self.tokenizer.pad_token_id, self.device)
            if 'row_labels' in f or 'col_labels' in f:
                raise ValueError('标签不得进入预测输入')
        except ValueError as exc:
            return Prediction('', 0, 'verifier_source_limit_or_marker'), {'failure': str(exc), 'tags': []}
        self.model.eval()
        with torch.inference_mode(), autocast_context(self.device, self.cfg['precision']):
            output = self.model(**inputs)
            if any(not torch.isfinite(v).all() for v in output.values()):
                raise FloatingPointError('预测非有限')
            logits = output['logits'].float()[0]
            tags = logits.argmax(-1).tolist()
            detail = {'tags': tags, 'tag_names': [protocol.TAGS[t] for t in tags],
                'probabilities': logits.softmax(-1).cpu().tolist(), 'input_tokens': len(f['input_ids']),
                'coordinate_predictions': torch.stack((output['row_logits'][0].argmax(-1) - 1,
                    output['col_logits'][0].argmax(-1) - 1), -1).cpu().tolist(),
                'row_probabilities': output['row_logits'][0].float().softmax(-1).cpu().tolist(),
                'col_probabilities': output['col_logits'][0].float().softmax(-1).cpu().tolist(),
                'coordinate_source': 'learned_displacement_recurrence' if self.cfg['tracker'] else 'neural_heads',
                'computed_state_in_input': False, 'executor_used': False, 'new_prompt_facts': False,
                'feedback_source': 'language_model_multitask_calibrated',
                'precalibration_probabilities': output['precalibration_logits'][0].float().softmax(-1).cpu().tolist(),
                'precalibration_tags': output['precalibration_logits'][0].argmax(-1).cpu().tolist(),
                'calibration_biases': list(self.cfg['calibration_biases']), 'calibration_fit_split': 'dev'}
            if self.cfg['tracker']:
                for name, field in [('states', 'continuous_coordinate_predictions'),
                    ('obstacle_logits', 'obstacle_match_probabilities'),
                    ('boundary_logits', 'boundary_probabilities'), ('boundary_side_logits', 'boundary_side_probabilities')]:
                    value = output[name][0].float()
                    detail[field] = (value if name == 'states' else value.sigmoid()).cpu().tolist()
                detail['learned_displacement_vectors'] = (self.model.classifier.transition.weight.detach().float() * 5).cpu().tolist()
        self.calls += 1
        pred = Prediction(protocol.aggregate(tags, len(actions)), 0)
        if path:
            write_json(path, {'key': key, 'prediction': asdict(pred), 'detail': detail})
        return pred, detail
