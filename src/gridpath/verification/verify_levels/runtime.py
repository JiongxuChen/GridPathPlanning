"""在单进程作用域内复用既有训练/评价器；退出时恢复所有适配。"""
from contextlib import contextmanager
from ..experiments import config as baseline
from ..experiments.data import ROOT, MANIFEST, canonical_row
from ..training_config import read_json, write_json, digest, sha256, model_keys
from ..planning import protocol
from . import level_for
from . import config, representation


def evaluation_binding(method, model, split):
    gcfg, gpath, gb = baseline.completed_model("v3", model, "generate")
    vcfg, vpath, vb = config.completed_model(method, model)
    cfg = {**gcfg, "method": vcfg["method"], "representation_level": vcfg["representation_level"],
           "level_number": vcfg["level_number"], "level_title": vcfg["level_title"]}
    def files(path):
        return {k: v for k, v in read_json(path / "checkpoint.json")["files"].items()
                if k != "training_state.pt"}
    payload = {"method": vcfg["method"], "model": model, "split": split,
               "G": gb["fingerprint"], "V": vb["fingerprint"],
               "G_files": files(gpath), "V_files": files(vpath), "dataset": sha256(MANIFEST),
               "protocol": "G60_C140_R80_four_routes_one_attempt_4level"}
    return cfg, vcfg, {"fingerprint": digest(payload), **payload}, gpath, vpath


def freeze_development(method, write=True, models=None):
    """冻结已完成的dev身份和评价模型集合，不比较四等级分数选赢家。"""
    method = level_for(method)[3]
    total = read_json(ROOT / f"results/{method}/summary_dev.json")
    if not total["complete"]:
        raise ValueError("先完成所选模型的开发评价；不设置最低分数要求")
    if models is not None and set(models) != set(total["models"]):
        raise ValueError("开发汇总模型集合不一致")
    result = {
        "method": method, "selected": {"model": "t5_base"},
        "candidates": [{"model": m, "dev_fingerprint": total["models"][m]["fingerprint"]}
                       for m in model_keys() if m in total["models"]],
        "selection": "事先固定T5-base主线；其他模型仅补充；四等级全部报告，无性能门槛",
    }
    path = ROOT / f"configs/{method}/primary_model.json"
    marker = ROOT / f"manifests/test_usage_{method}.json"
    if write:
        if path.exists() and read_json(path) != result and marker.exists():
            raise ValueError("测试已开始，不能更改冻结的开发身份或模型集合")
        write_json(path, result)
    return result


def enrich_report(base_report, model, cfg, data, split, cases, fixed, binding, ledger):
    """沿用全部旧栏目，增加G/R派生逐步诊断与表示长度。"""
    from ..planning.verification import metrics
    report = base_report(model, cfg, data, split, cases, fixed, binding, ledger)
    report["state_tracking"] = {
        "level": cfg["representation_level"], "number": cfg["level_number"],
        "title": cfg["level_title"], "design": "cumulative_information",
        "executor_used_in_model_prediction": False,
        "geometric_rule_facts_precomputed": cfg["level_number"] == 4,
        "max_verify_source_tokens": 2048,
    }
    by_id = {c["sample_id"]: c for c in cases}
    panels = {"fixed_C140": fixed}
    report["derived_verifier_diagnostics"] = {}
    for panel, key in (("generated_G60", "generate"), ("controlled_R80", "repair_seeds")):
        selected = [by_id[r["sample_id"]] for r in data[split + "_" + key]]
        rows = [canonical_row({**r, "task": "VERIFY", "candidate_plan": protocol.actions_of(c["initial"]["text"])})
                for r, c in zip(data[split + "_" + key], selected, strict=True)]
        report["derived_verifier_diagnostics"][panel] = metrics(rows, [
            {"prediction": c["self_verification"]["prediction"],
             "detail": c["self_verification"]["detail"]} for c in selected])
        panels[panel] = selected
    report["representation_lengths"] = {}
    for panel, selected in panels.items():
        lengths = [c["self_verification"]["detail"]["input_tokens"] for c in selected
                   if "input_tokens" in c["self_verification"]["detail"]]
        report["representation_lengths"][panel] = {
            "count": len(selected), "accepted_with_token_count": len(lengths),
            "max_tokens": max(lengths, default=None),
            "mean_tokens": sum(lengths) / len(lengths) if lengths else None,
            "interface_failure_count": sum(c["self_verification"]["prediction"]["failure"] is not None
                                           for c in selected),
        }
    return report


@contextmanager
def active(method):
    """适配只在本进程有效；原文件、旧检查点和旧实验配置均不改写。"""
    from ..experiments import training, evaluation
    key, _, _, method = level_for(method)
    base_report = evaluation.report_for
    changes = [
        (protocol, "render", lambda grid, candidate: representation.render(grid, candidate, key)),
        (training, "binding_for", config.binding_for),
        (training, "budget", config.budget),
        (evaluation, "evaluation_binding", evaluation_binding),
        (evaluation, "budget", config.budget),
        (evaluation, "select_primary", freeze_development),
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
    # 避免旧训练器的“已完成”分支把新方法交回旧配置注册表。
    if (directory / "completed.json").exists():
        config.completed_model(method, model)
        return read_json(directory / "completed.json")
    with active(method):
        return training.run(cfg["method"], model, "verify", pilot=pilot)
