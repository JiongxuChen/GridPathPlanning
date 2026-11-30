"""一次神经前向同时预测状态与诊断；没有执行器或坐标真值输入。"""
from dataclasses import asdict
import time
import torch
from ..training_config import digest, read_json, write_json
from ..inference import Prediction, autocast_context
from ..planning.protocol import actions_of, aggregate, TAGS
from ..planning import protocol
from . import METHOD
from ..verify_multitask_tracker.features import collate,feature


class Verifier:
    def __init__(self, model, tokenizer, cfg, budget=None, cache=None):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        self.budget, self.cache = budget, cache
        self.device = next(model.parameters()).device
        self.calls = self.hits = 0
        self.seconds = 0.

    def __call__(self, grid, candidate):
        actions = actions_of(candidate)
        key = digest({"grid": {"size": [grid.rows, grid.cols], "start": grid.start,
                               "goal": grid.goal, "obstacles": sorted(grid.obstacles)},
                      "candidate": actions, "method": self.cfg["method"]})
        path = self.cache / (key + ".json") if self.cache else None
        if path and path.exists():
            saved = read_json(path)
            if saved["key"] != key:
                raise ValueError("验证缓存身份不符")
            self.hits += 1
            return Prediction(**saved["prediction"]), saved["detail"]
        if self.budget:
            self.budget.check(reserve_seconds=30)
        try:
            if grid.rows != 6 or grid.cols != 6:
                raise ValueError("当前坐标头只评价6×6")
            if len(actions) > self.cfg["max_plan_actions"]:
                raise ValueError("候选超过动作上限")
            f = feature(self.tokenizer, grid, actions, self.cfg["verify_source_tokens"])
            if "row_labels" in f or "col_labels" in f:
                raise ValueError("模型预测不得构造坐标真值")
        except ValueError as exc:
            return Prediction("", 0, "verifier_source_limit_or_marker"), {"failure": str(exc), "tags": []}
        inputs, _, _ = collate([f], self.tokenizer.pad_token_id, self.device)
        self.model.eval()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        with torch.inference_mode(), autocast_context(self.device, self.cfg["precision"]):
            output = self.model(**inputs)
            if any(not torch.isfinite(value).all() for value in output.values()):
                raise FloatingPointError("多任务预测非有限")
            logits = output["logits"].float()[0]
            tags = logits.argmax(-1).tolist()
            coords = torch.stack((output["row_logits"][0].argmax(-1) - 1,
                                  output["col_logits"][0].argmax(-1) - 1), -1).cpu().tolist()
            detail = {"tags": tags, "tag_names": [TAGS[t] for t in tags],
                      "probabilities": logits.softmax(-1).cpu().tolist(), "input_tokens": len(f["input_ids"]),
                      "coordinate_predictions": coords,
                      "row_probabilities": output["row_logits"][0].float().softmax(-1).cpu().tolist(),
                      "col_probabilities": output["col_logits"][0].float().softmax(-1).cpu().tolist(),
                      "coordinate_source": "learned_displacement_recurrence", "computed_state_in_input": False,
                      "feedback_source": "language_model_multitask_calibrated", "executor_used": False,
                      "continuous_coordinate_predictions": output["states"][0].float().cpu().tolist(),
                      "obstacle_match_probabilities": output["obstacle_logits"][0].float().sigmoid().cpu().tolist(),
                      "boundary_probabilities": output["boundary_logits"][0].float().sigmoid().cpu().tolist(),
                      "boundary_side_probabilities": output["boundary_side_logits"][0].float().sigmoid().cpu().tolist(),
                      "precalibration_probabilities": output["precalibration_logits"][0].float().softmax(-1).cpu().tolist(),
                      "precalibration_tags": output["precalibration_logits"][0].argmax(-1).cpu().tolist(),
                      "calibration_biases": list(self.cfg["calibration_biases"]),
                      "calibration_fit_split": "dev" if self.cfg["method"]==METHOD else None,
                      "new_prompt_facts": False,
                      "learned_displacement_vectors": (self.model.classifier.transition.weight.detach().float()*5).cpu().tolist()}
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.seconds += time.perf_counter() - began
        self.calls += 1
        prediction = Prediction(aggregate(tags, len(actions)), 0)
        if path:
            write_json(path, {"key": key, "prediction": asdict(prediction), "detail": detail})
        return prediction, detail
