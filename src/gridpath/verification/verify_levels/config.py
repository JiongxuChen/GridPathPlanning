"""状态提示配置的独立指纹；只读依赖baseline v3 G。"""
import importlib.metadata
from pathlib import Path
import yaml

from ..experiments import config as baseline
from ..experiments.data import ROOT, MANIFEST, load
from ..training_config import digest, read_json, sha256
from ..training_helpers import validate_checkpoint
from . import level_for

RECIPE = ROOT / "configs/verify_4level.yaml"
LEDGER = baseline.LEDGER


def config_for(method, model, role="verify"):
    key, number, title, method = level_for(method)
    if role != "verify":
        raise ValueError("四等级只训练V；G和修复模型只读复用当前v3")
    # 只读取中立共同配置和当前配置，不访问旧验证改进的配置或产物。
    base = baseline.config_for("v3", model, "verify")
    recipe = yaml.safe_load(RECIPE.read_text())
    if (recipe["version"] != "gridpath.verify_4level.1"
            or recipe["primary_model"] != "t5_base"
            or recipe["representation_design"] != "cumulative_information"
            or recipe["checkpoint_policy"] != "fixed_final_epoch_latest"
            or recipe["generator_source"] != "v3"
            or recipe["roles"] != ["verify"]
            or recipe["verifier"] != "structured_step_tagger"):
        raise ValueError("四等级固定T5-base主线、嵌套表示、独立V和末遍权重")
    return {**base, **recipe, "method": method, "model_key": model,
            "representation_level": key, "level_number": number, "level_title": title,
            "role": "verify", "structured": True,
            "run_directory": f"checkpoints/{method}/{model}/verify",
            "max_updates": 750, "evaluate_steps": [250, 500, 750],
            "max_target_tokens": 64, "generation_tokens": 64}


def source_files():
    # 新模块放在experiments之外，避免其原来的glob改变既有G/V指纹。
    files = baseline.source_files("v3") + list(Path(__file__).parent.glob("*.py"))
    files += [RECIPE, ROOT / "src/gridpath/planning/model.py",
              ROOT / "src/gridpath/planning/verification.py",
              ROOT / "scripts/internal/verify_4level_v3.py", ROOT / "scripts/internal/run_verify_4level_v3.sh"]
    return sorted(set(files))


def binding_for(method, model, role="verify", verify_weights=False):
    cfg = config_for(method, model, role)
    data = load(["train_verify", "dev_verify"])
    _, generator, gb = baseline.completed_model("v3", model, "generate")
    payload = {
        "experiment": "verify_4level", "config": cfg, "dataset": sha256(MANIFEST),
        "model": baseline.pretrained_card(model, cfg, verify_weights),
        "train_sample_ids": digest([r["sample_id"] for r in data["train_verify"]]),
        "sources": {str(p.relative_to(ROOT)): sha256(p) for p in source_files()},
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")},
        "baseline_G": {"training_fingerprint": gb["fingerprint"],
                       "files": read_json(generator / "checkpoint.json")["files"]},
    }
    return cfg, data["train_verify"], data["dev_verify"], {"fingerprint": digest(payload), **payload}


def completed_model(method, model, role="verify"):
    cfg, _, _, identity = binding_for(method, model, role)
    run = ROOT / cfg["run_directory"]
    if not (run / "completed.json").exists():
        raise FileNotFoundError(f"尚未训练完成：{cfg['method']}/{model}")
    done = read_json(run / "completed.json")
    meta = validate_checkpoint(run / "latest", identity["fingerprint"])
    if (done["fingerprint"] != identity["fingerprint"] or meta["binding"] != identity
            or done["state"] != meta["state"] or done["state"]["global_step"] != 750
            or done["state"]["consumed_examples"] != 3000):
        raise ValueError("需要本等级独立训练、来源一致的第三遍末权重")
    return cfg, run / "latest", identity


def budget(method, model, stage):
    from ..resources import GPUBudget
    cfg = config_for(method, model)
    return GPUBudget(LEDGER, cfg["gpu_hours_cap"], cfg["session_wall_seconds"],
                     f"{cfg['method']}:{model}:{stage}")
