#!/usr/bin/env python3
"""学习坐标的多任务验证与取消辅助监督的消融；正式任务仅由用户启动。"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()) / "src"))

from gridpath.training_config import model_keys, read_json
from gridpath.experiments.data import ROOT
from gridpath.verify_multitask import METHOD, VARIANTS, method_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pilot", "train", "evaluate", "test", "summarize", "review", "compare"))
    parser.add_argument("--models", nargs="+", choices=("all", *model_keys()), default=["t5_base"])
    parser.add_argument("--variants", nargs="+", choices=("multitask", "no_aux"), default=list(VARIANTS))
    parser.add_argument("--split", choices=("dev", "test_id", "test_ood"))
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or ("all" in args.models and len(args.models) > 1):
        parser.error("模型不能重复，all不能混用")
    if len(set(args.variants)) != len(args.variants):
        parser.error("消融选项不能重复")
    models = list(model_keys()) if args.models == ["all"] else args.models
    if args.mode in ("prepare", "pilot", "train", "evaluate") and args.split not in (None, "dev"):
        parser.error("准备/训练/开发评价不接受测试分区")
    if args.mode == "test" and args.split == "dev":
        parser.error("test只接受test_id/test_ood")
    if args.mode == "prepare":
        from gridpath.verify_multitask.preparation import prepare
        print(json.dumps(prepare(args.variants, models), ensure_ascii=False, indent=2))
        return
    if args.mode in ("pilot", "train"):
        from gridpath.verify_multitask.runtime import train
        for variant in args.variants:
            for model in models:
                print(f"{method_for(variant)}/{model}: {args.mode}", flush=True)
                result = train(variant, model, pilot=True)
                if result.get("status") == "stopped":
                    raise SystemExit(130)
                if args.mode == "train":
                    result = train(variant, model)
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
                if result.get("status") == "stopped":
                    raise SystemExit(130)
        return
    from gridpath.verify_multitask.runtime import active, freeze_development
    from gridpath.verify_multitask.reporting import compare
    from gridpath.experiments import evaluation
    splits = [args.split] if args.split else ["test_id", "test_ood"] if args.mode == "test" else ["dev"]
    for split in splits:
        if args.mode != "compare":
            for variant in args.variants:
                method = method_for(variant)
                marker = ROOT / f"manifests/test_usage_{method}.json"
                if split == "dev" and args.mode in ("evaluate", "summarize") and marker.exists():
                    frozen = read_json(ROOT / f"configs/{method}/primary_model.json")
                    if set(models) != {c["model"] for c in frozen["candidates"]}:
                        raise ValueError("测试已开始，不能更改开发模型集合")
                with active(method):
                    if args.mode in ("evaluate", "test"):
                        for model in models:
                            print(f"{method}/{model}/{split}", flush=True)
                            evaluation.run(method, model, split)
                    if args.mode in ("evaluate", "test", "summarize"):
                        evaluation.summarize_files(method, split, models)
                    if split == "dev" and args.mode in ("evaluate", "summarize"):
                        freeze_development(method, models=models)
                    if args.mode in ("evaluate", "test", "review"):
                        print(evaluation.review(method, split, models), flush=True)
        if args.mode in ("evaluate", "test", "compare"):
            print(json.dumps(compare(args.variants, models, split), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
