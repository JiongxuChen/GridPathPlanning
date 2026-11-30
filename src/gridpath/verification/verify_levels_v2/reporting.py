"""四档与v2的配对比较；所有指标读取独立产物，不使用旧改进结果。"""
import csv
import io
from ..experiments.data import ROOT
from ..training_config import read_json, write_json
from . import level_for


def verify_pair(baseline_directory, current_directory):
    """不允许用更换G、初始候选或执行器修复输出制造V改进。"""
    for folder in ("cases", "verification_cases"):
        a = {p.name for p in (baseline_directory / folder).glob("*.json")}
        b = {p.name for p in (current_directory / folder).glob("*.json")}
        if a != b or len(a) != (120 if folder == "cases" else 80):
            raise ValueError("基线与本等级逐例文件集合不一致")
        for name in sorted(a):
            x, y = (read_json(directory / folder / name)
                    for directory in (baseline_directory, current_directory))
            if x["row_digest"] != y["row_digest"] or x["executor_feedback"] != y["executor_feedback"]:
                raise ValueError("配对样本或真值不同：" + name)
            if folder == "cases":
                if (x["initial"] != y["initial"]
                        or any(x["outcomes"][k] != y["outcomes"][k]
                               for k in ("executor_prompt", "executor_prefix"))):
                    raise ValueError("共用G、候选或执行器反馈修复发生变化：" + name)


def compare(levels, models, split):
    methods = [level_for(level)[3] for level in levels]
    reports = {}
    for method in ("v2", *methods):
        reports[method] = {}
        for model in models:
            directory = ROOT / f"results/{method}/{model}/{split}"
            report = read_json(directory / "summary.json")
            if (report["method"] != method or report["model"] != model
                    or report["split"] != split):
                raise ValueError("汇总身份不一致")
            if method != "v2":
                verify_pair(ROOT / f"results/v2/{model}/{split}", directory)
            reports[method][model] = report
    path_rows, verification_rows = [], []
    for method, models_report in reports.items():
        for model, report in models_report.items():
            for panel, body in report["panels"].items():
                path_rows.append({"method": method, "model": model, "panel": panel,
                                  "verifier": "offline_scoring", "repair": "direct", **body["direct"]})
                for verifier, route in body["feedback_routes"].items():
                    for repair, metrics in route["repairs"].items():
                        path_rows.append({"method": method, "model": model, "panel": panel,
                                          "verifier": verifier, "repair": repair, **metrics})
                for verifier, metrics in body["verification"].items():
                    verification_rows.append({"method": method, "model": model, "panel": panel,
                                              "verifier": verifier, **metrics})
            for panel, key in (("fixed_V80", "fixed_verification"),
                               ("all_candidates", "verification_all_candidates")):
                for verifier, metrics in report[key].items():
                    verification_rows.append({"method": method, "model": model, "panel": panel,
                                              "verifier": verifier, **metrics})
    out = ROOT / "results/verify_4level"
    result = {"baseline": "v2", "methods": methods, "requested_models": list(models),
              "split": split, "same_G_and_executor_outputs": True,
              "model_or_level_selected_on_test": False,
              "test_status": "已公开固定测试的配对复核，不是新盲测" if split != "dev" else "开发评价",
              "reports": reports}
    write_json(out / f"comparison_{split}.json", result)
    for name, rows in (("metrics", path_rows), ("verification", verification_rows)):
        columns = ["method", "model", "panel", "verifier"] + (["repair"] if name == "metrics" else [])
        columns += sorted({k for row in rows for k, v in row.items()
                           if k not in columns and not isinstance(v, (dict, list))})
        text = io.StringIO()
        writer = csv.DictWriter(text, columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v for k, v in row.items() if k in columns})
        (out / f"{name}_{split}.csv").write_text(text.getvalue())
    return {k: v for k, v in result.items() if k != "reports"}
