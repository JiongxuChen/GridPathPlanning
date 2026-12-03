"""多任务与no_aux配对比较；同样本、同G、同主损失，仅辅助监督权重不同。"""
import csv
import io
from ..experiments.data import ROOT
from ..training_config import read_json, write_json
from ..verify_levels.reporting import verify_pair
from . import METHOD, ABLATION, method_for


def compare(variants, models, split):
    methods = [method_for(v) for v in variants]
    reports = {}
    optional = {}
    for method in ("v3", *methods):
        reports[method] = {}
        for model in models:
            directory = ROOT / f"results/{method}/{model}/{split}"
            report = read_json(directory / "summary.json")
            if (report["method"], report["model"], report["split"]) != (method, model, split):
                raise ValueError("比较报告身份不符")
            if method != "v3":
                verify_pair(ROOT / f"results/v3/{model}/{split}", directory)
            reports[method][model] = report
    # 格式整理输入/预算相同，但没有预测坐标融合；是参考，非单因素消融。
    for model in models:
        path = ROOT / f"results/improvement_verify_format/{model}/{split}/summary.json"
        if path.exists():
            verify_pair(ROOT / f"results/v3/{model}/{split}", path.parent)
            optional[model] = read_json(path)
    if METHOD in methods and ABLATION in methods:
        for model in models:
            from .config import config_for
            a, b = (config_for(method, model) for method in (METHOD, ABLATION))
            excluded = {"method", "auxiliary_weight", "run_directory"}
            if {k: v for k, v in a.items() if k not in excluded} != {k: v for k, v in b.items() if k not in excluded}:
                raise ValueError("聚焦消融只能改变辅助监督权重")
    result = {"baseline": "v3", "methods": methods, "requested_models": list(models),
              "split": split, "same_G_and_executor_outputs": True,
              "test_status": "开发评价" if split == "dev" else "已公开固定测试的配对复核，不是新盲测",
              "ablation": "相同结构、初始化和主损失，分别三遍训练，坐标辅助权重0.5与0",
              "reports": reports, "optional_format_reference": optional}
    paths, verification, coordinates = [], [], []
    export = {**reports}
    if optional:
        export["improvement_verify_format"] = optional
    for reference in ("improvement_verify_first_error", "improvement_verify_first_error_greedy"):
        present = {}
        for model in models:
            path = ROOT / f"results/{reference}/{model}/{split}/summary.json"
            if path.exists():
                verify_pair(ROOT / f"results/v3/{model}/{split}", path.parent)
                present[model] = read_json(path)
        if present:
            export[reference] = present
    result["optional_prior_references"] = {k: v for k, v in export.items() if k not in reports}
    write_json(ROOT / f"results/{METHOD}/comparison_{split}.json", result)
    for method, selected in export.items():
        for model, report in selected.items():
            for panel, scores in report.get("auxiliary_coordinate_metrics", {}).items():
                coordinates.append({"method": method, "model": model, "panel": panel, **scores})
            for panel, body in report["panels"].items():
                paths.append({"method": method, "model": model, "panel": panel,
                              "verifier": "offline_scoring", "repair": "direct", **body["direct"]})
                for verifier, route in body["feedback_routes"].items():
                    for repair, metrics in route["repairs"].items():
                        paths.append({"method": method, "model": model, "panel": panel,
                                      "verifier": verifier, "repair": repair, **metrics})
                for verifier, metrics in body["verification"].items():
                    verification.append({"method": method, "model": model, "panel": panel,
                                         "verifier": verifier, **metrics})
            for panel, key in (("fixed_C140", "fixed_verification"), ("all_candidates", "verification_all_candidates")):
                for verifier, metrics in report[key].items():
                    verification.append({"method": method, "model": model, "panel": panel,
                                         "verifier": verifier, **metrics})
    for name, rows in (("metrics", paths), ("verification", verification), ("coordinates", coordinates)):
        columns = ["method", "model", "panel"] + ([] if name == "coordinates" else ["verifier"])
        columns += ["repair"] if name == "metrics" else []
        columns += sorted({k for row in rows for k, v in row.items()
                           if k not in columns and not isinstance(v, (dict, list))})
        stream = io.StringIO()
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v for k, v in row.items() if k in columns})
        (ROOT / f"results/{METHOD}/comparison_{name}_{split}.csv").write_text(stream.getvalue())
    return {k: v for k, v in result.items() if k not in ("reports", "optional_format_reference", "optional_prior_references")}
