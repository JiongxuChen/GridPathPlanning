"""新候选使用冻结pathwise main同一BF16前向＋保存概率的四偏置解码。"""
from copy import deepcopy
from dataclasses import asdict

from baseline.common.inference import Prediction
from baseline.planning.protocol import actions_of, TAGS
from baseline.common.training_config import read_json, write_json, digest
from improve_verify.tracker_components.verification import Verifier as RawVerifier
from improve_verify.pathwise_tracker import calibration


class Verifier:
    def __init__(self, model, tokenizer, cfg, biases, identity, budget=None, cache=None):
        self.raw = RawVerifier(model, tokenizer, cfg, budget, cache=None)
        self.biases = list(biases)
        self.identity, self.cache = identity, cache
        self.hits = 0

    @property
    def calls(self):
        return self.raw.calls

    @property
    def seconds(self):
        return self.raw.seconds

    def __call__(self, grid, candidate):
        key = digest({'schema': 'pathwise_main_repair_verifier.v1', 'identity': self.identity,
            'biases': self.biases, 'candidate': actions_of(candidate),
            'grid': {'rows': grid.rows, 'cols': grid.cols, 'start': grid.start,
                     'goal': grid.goal, 'obstacles': sorted(grid.obstacles)}})
        path = self.cache/(key+'.json') if self.cache is not None else None
        if path and path.exists():
            value = read_json(path)
            if value['key'] != key or value['identity'] != self.identity or value['biases'] != self.biases:
                raise ValueError('候选V缓存的权重或校准身份不符')
            self.hits += 1
            return Prediction(**value['prediction']), value['detail']
        raw, detail = self.raw(grid, candidate)
        if raw.failure is not None:
            return raw, detail
        probabilities = detail['probabilities']
        tags, text = calibration.decode(probabilities, self.biases)
        calibrated = {**deepcopy(detail), 'tags': tags, 'tag_names': [TAGS[t] for t in tags],
            'probabilities': (calibration.calibrated_probabilities(probabilities, self.biases)
                              if any(self.biases) else deepcopy(probabilities)),
            'raw_probabilities': probabilities, 'calibration_biases': self.biases,
            'calibration_fit_split': 'dev', 'calibration_identity': self.identity,
            'feedback_source': 'language_model_multitask_pathwise',
            'executor_used': False, 'computed_state_in_input': False, 'new_prompt_facts': False}
        prediction = Prediction(text, 0)
        if path:
            write_json(path, {'key': key, 'identity': self.identity, 'biases': self.biases,
                              'prediction': asdict(prediction), 'detail': calibrated})
        return prediction, calibrated
