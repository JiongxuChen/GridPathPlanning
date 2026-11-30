#!/usr/bin/env python3
"""四等级验证实验统一入口；正式训练/评价仅由用户启动。"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()) / "src"))

from gridpath.verify_levels import LEVELS, level_for
from gridpath.training_config import model_keys, read_json
from gridpath.experiments.data import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pilot", "train", "evaluate", "test",
                                         "summarize", "review", "compare"))
    parser.add_argument("--levels", nargs="+", choices=("all", *LEVELS), default=["all"])
    parser.add_argument("--models", nargs="+", choices=("all", *model_keys()), default=["t5_base"])
    parser.add_argument("--split", choices=("dev", "test_id", "test_ood"))
    args = parser.parse_args()
    def expand(values, choices):
        if len(set(values)) != len(values) or ("all" in values and len(values) > 1):
            parser.error("模型/等级不能重复，all不能与其他选项混用")
        return list(choices) if values == ["all"] else values
    levels = expand(args.levels, LEVELS)
    models = expand(args.models, model_keys())
    if args.mode in ("prepare", "pilot", "train", "evaluate") and args.split not in (None, "dev"):
        parser.error("准备、训练和开发评价不接受测试分区")
    if args.mode == "test" and args.split == "dev":
        parser.error("test只接受test_id/test_ood；省略--split时依次评价两套测试")
    if args.mode == "prepare":
        from gridpath.verify_levels.preparation import prepare
        report = prepare(levels, models)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    if args.mode in ("train", "pilot"):
        from gridpath.verify_levels.runtime import train
        for level in levels:
            for model in models:
                print(f"{level_for(level)[3]}：{args.mode} {model}", flush=True)
                # 10步pilot从同一检查点续训，包含在750步/三遍中。
                result = train(level, model, pilot=True)
                if result.get("status") == "stopped":
                    raise SystemExit(130)
                if args.mode == "train":
                    result = train(level, model)
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
                if result.get("status") == "stopped":
                    raise SystemExit(130)
        return
    splits = ([args.split] if args.split else
              ["test_id", "test_ood"] if args.mode == "test" else ["dev"])
    from gridpath.verify_levels.reporting import compare
    from gridpath.verify_levels.runtime import active, freeze_development
    from gridpath.experiments import evaluation
    for split in splits:
        if args.mode != "compare":
            for level in levels:
                method = level_for(level)[3]
                marker = ROOT / f"manifests/test_usage_{method}.json"
                if args.mode in ("evaluate", "summarize") and split == "dev" and marker.exists():
                    frozen = read_json(ROOT / f"configs/{method}/primary_model.json")
                    if set(models) != {c["model"] for c in frozen["candidates"]}:
                        raise ValueError("测试已开始，拒绝覆盖不同模型集合的开发汇总")
                with active(method):
                    if args.mode in ("evaluate", "test"):
                        for model in models:
                            print(f"{method}：{split} {model}", flush=True)
                            evaluation.run(method, model, split)
                    if args.mode in ("evaluate", "test", "summarize"):
                        evaluation.summarize_files(method, split, models)
                    if split == "dev" and args.mode in ("evaluate", "summarize"):
                        freeze_development(method, models=models)
                    if args.mode in ("evaluate", "test", "review"):
                        print(evaluation.review(method, split, models), flush=True)
        if args.mode in ("evaluate", "test", "compare"):
            print(json.dumps(compare(levels, models, split), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
