"""主方法与消融各自独立训练；不改动任何既有实验指纹。"""
import importlib.metadata
from pathlib import Path
import yaml
from ..experiments import config as baseline
from ..experiments.data import ROOT, MANIFEST, load
from ..training_config import digest, read_json, sha256
from ..training_helpers import validate_checkpoint
from . import METHOD, ABLATION, method_for

RECIPE = ROOT / "configs/verify_multitask.yaml"
LEDGER = baseline.LEDGER


def config_for(method, model, role="verify"):
    method = method_for(method)
    if role != "verify":
        raise ValueError("多任务方法只训练V，生成及修复复用当前v3 G")
    base = baseline.config_for("v3", model, role)
    recipe = yaml.safe_load(RECIPE.read_text())
    expected = {"version": "gridpath.verify_multitask.1", "primary_model": "t5_base", "stage": "Part 2",
                "generator_source": "v3", "roles": ["verify"], "verifier": "learned_coordinate_multitask",
                "representation": "raw_grid_numbered_actions", "diagnostic_loss": "balanced_prefix_and_decision",
                "auxiliary_weight": .5, "coordinate_classes": 8, "grid_side": 6, "decoder": "local_greedy",
                "checkpoint_policy": "fixed_final_epoch_latest", "verification_target_tokens": 64, "path_target_tokens": 256}
    if recipe != expected:
        raise ValueError("多任务协议固定，不按测试调辅助权重、目标或判定")
    return {**base, **recipe, "method": method, "model_key": model, "structured": True,
            "auxiliary_weight": 0. if method == ABLATION else .5,
            "run_directory": f"checkpoints/{method}/{model}/verify"}


def source_files():
    files = baseline.source_files("v3") + list(Path(__file__).parent.glob("*.py"))
    files += [RECIPE, ROOT / "src/gridpath/planning/model.py", ROOT / "src/gridpath/planning/verification.py",
              ROOT / "src/gridpath/verify_levels/__init__.py", ROOT / "src/gridpath/verify_levels/representation.py",
              ROOT / "src/gridpath/verify_levels/reporting.py", ROOT / "scripts/internal/verify_multitask_v3.py",
              ROOT / "scripts/internal/run_verify_multitask_v3.sh"]
    return sorted(set(files))


def binding_for(method, model, role="verify", verify_weights=False):
    cfg = config_for(method, model, role)
    data = load(["train_verify", "dev_verify"])
    _, generator, gb = baseline.completed_model("v3", model, "generate")
    payload = {"experiment": METHOD, "config": cfg, "dataset": sha256(MANIFEST),
               "model": baseline.pretrained_card(model, cfg, verify_weights),
               "train_sample_ids": digest([r["sample_id"] for r in data["train_verify"]]),
               "sources": {str(p.relative_to(ROOT)): sha256(p) for p in source_files()},
               "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")},
               "initialization": "same_network_and_seed42_for_both_variants",
               "baseline_G": {"training_fingerprint": gb["fingerprint"],
                              "files": read_json(generator / "checkpoint.json")["files"]}}
    return cfg, data["train_verify"], data["dev_verify"], {"fingerprint": digest(payload), **payload}


def completed_model(method, model, role="verify"):
    cfg, _, _, identity = binding_for(method, model, role)
    run = ROOT / cfg["run_directory"]
    if not (run / "completed.json").exists():
        raise FileNotFoundError(f"先完成{cfg['method']}/{model}三遍训练")
    done = read_json(run / "completed.json")
    meta = validate_checkpoint(run / "latest", identity["fingerprint"])
    if (done["fingerprint"] != identity["fingerprint"] or meta["binding"] != identity
            or done["state"] != meta["state"] or done["state"]["global_step"] != 750
            or done["state"]["consumed_examples"] != 3000):
        raise ValueError("必须使用本方法来源一致的三遍末权重")
    return cfg, run / "latest", identity


def budget(method, model, stage):
    from ..resources import GPUBudget
    cfg = config_for(method, model)
    return GPUBudget(LEDGER, cfg["gpu_hours_cap"], cfg["session_wall_seconds"], f"{cfg['method']}:{model}:{stage}")
