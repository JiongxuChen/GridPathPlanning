"""只在独立进程作用域适配训练/评价，保持旧实验源码不变。"""
from contextlib import contextmanager
from ..experiments import config as baseline
from ..experiments.data import ROOT, MANIFEST, canonical_row
from ..training_config import digest, read_json, write_json, sha256, model_keys
from ..planning import protocol
from ..verify_levels.representation import render
from . import method_for
from . import config, targets, objective
from .model import MultitaskVerifier
from .verification import Verifier


def evaluation_binding(method, model, split):
    method = method_for(method)
    gcfg, gpath, gb = baseline.completed_model("v3", model, "generate")
    vcfg, vpath, vb = config.completed_model(method, model)
    cfg = {**gcfg, "method": method, "auxiliary_weight": vcfg["auxiliary_weight"]}
    def files(path):
        return {k: v for k, v in read_json(path / "checkpoint.json")["files"].items()
                if k != "training_state.pt"}
    payload = {"method": method, "model": model, "split": split, "G": gb["fingerprint"], "V": vb["fingerprint"],
               "G_files": files(gpath), "V_files": files(vpath), "dataset": sha256(MANIFEST),
               "auxiliary_weight": vcfg["auxiliary_weight"],
               "protocol": "G60_C140_R80_four_routes_one_attempt_multitask"}
    return cfg, vcfg, {"fingerprint": digest(payload), **payload}, gpath, vpath


def freeze_development(method, write=True, models=None):
    method = method_for(method)
    total = read_json(ROOT / f"results/{method}/summary_dev.json")
    if not total["complete"] or (models is not None and set(models) != set(total["models"])):
        raise ValueError("先按同一模型集合完成开发评价；无性能门槛")
    result = {"method": method, "selected": {"model": "t5_base"},
              "candidates": [{"model": m, "dev_fingerprint": total["models"][m]["fingerprint"]}
                             for m in model_keys() if m in total["models"]],
              "selection": "固定T5-base主线，辅助监督及no_aux消融全部报告，不按测试选配置"}
    path = ROOT / f"configs/{method}/primary_model.json"
    if write:
        if (path.exists() and read_json(path) != result
                and (ROOT / f"manifests/test_usage_{method}.json").exists()):
            raise ValueError("测试已开始，不能更改开发身份或模型集合")
        write_json(path, result)
    return result


def enrich_report(base_report, model, cfg, data, split, cases, fixed, binding, ledger):
    from ..planning.verification import metrics
    report = base_report(model, cfg, data, split, cases, fixed, binding, ledger)
    report["multitask_model"] = {"representation": "raw_grid_numbered_actions",
                                 "auxiliary_weight": cfg["auxiliary_weight"],
                                 "coordinate_source_in_prediction": "neural_heads",
                                 "computed_state_in_input": False, "executor_used_in_model_prediction": False,
                                 "new_training_records": 0, "decoder": "local_greedy"}
    by_id = {c["sample_id"]: c for c in cases}
    panels = {"fixed_C140": (data[split + "_verify"], fixed)}
    report["derived_verifier_diagnostics"] = {}
    for panel, key in (("generated_G60", "generate"), ("controlled_R80", "repair_seeds")):
        selected = [by_id[r["sample_id"]] for r in data[split + "_" + key]]
        rows = [canonical_row({**r, "task": "VERIFY", "candidate_plan": protocol.actions_of(c["initial"]["text"])})
                for r, c in zip(data[split + "_" + key], selected, strict=True)]
        report["derived_verifier_diagnostics"][panel] = metrics(rows, [
            {"prediction": c["self_verification"]["prediction"], "detail": c["self_verification"]["detail"]}
            for c in selected])
        panels[panel] = rows, selected
    report["auxiliary_coordinate_metrics"] = {
        panel: targets.coordinate_metrics(rows, selected) for panel, (rows, selected) in panels.items()}
    return report


def evaluate_dev(network, tokenizer, rows, cfg, resource):
    from ..planning.verification import metrics
    from ..data_schema import grid_from_record
    verifier = Verifier(network, tokenizer, cfg, resource)
    predictions, cases = [], []
    for row in rows:
        p, detail = verifier(grid_from_record(row), row["candidate_plan"])
        predictions.append({"sample_id": row["sample_id"], "prediction": p.__dict__, "detail": detail})
        cases.append({"sample_id": row["sample_id"], "self_verification": {"detail": detail}})
    return {"count": len(rows), "metrics": metrics(rows, predictions), "predictions": predictions,
            "auxiliary_coordinate_metrics": targets.coordinate_metrics(rows, cases)}


@contextmanager
def active(method):
    from ..experiments import training, evaluation
    from ..planning import model, verification
    method = method_for(method)
    original_feature = protocol.feature
    base_report = evaluation.report_for
    def feature(tokenizer, grid, candidate, limit, labels=None):
        result = original_feature(tokenizer, grid, candidate, limit, labels)
        if labels is not None:
            result.update(targets.coordinate_targets(grid, candidate, labels))
        return result
    changes = [
        (protocol, "render", lambda grid, candidate: render(grid, candidate, "format")),
        (protocol, "feature", feature), (model, "StepVerifier", MultitaskVerifier),
        (verification, "Verifier", Verifier), (training, "structured_update", objective.structured_update),
        (training, "evaluate_dev", evaluate_dev), (training, "binding_for", config.binding_for),
        (training, "budget", config.budget), (evaluation, "evaluation_binding", evaluation_binding),
        (evaluation, "budget", config.budget), (evaluation, "select_primary", freeze_development),
        (evaluation, "report_for", lambda *args: enrich_report(base_report, *args)),
    ]
    originals = [(module, name, getattr(module, name)) for module, name, _ in changes]
    try:
        for module, name, value in changes:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in reversed(originals):
            setattr(module, name, value)


def train(method, model, pilot=False):
    from ..experiments import training
    cfg = config.config_for(method, model)
    directory = ROOT / cfg["run_directory"]
    if (directory / "completed.json").exists():
        config.completed_model(method, model)
        return read_json(directory / "completed.json")
    with active(method):
        return training.run(cfg["method"], model, "verify", pilot=pilot)
