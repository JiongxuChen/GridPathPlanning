"""纯CPU准备：原G来源、冻结数据、四档分词长度与共享预算。"""
import shutil
import time
from ..data_schema import grid_from_record
from ..experiments.data import ROOT, MANIFEST, audit, load
from ..experiments.config import pretrained_card
from ..training_config import read_json, write_json, sha256
from ..planning.protocol import feature
from . import level_for
from . import config
from .runtime import active


def prepare(levels, models):
    from transformers import AutoTokenizer
    started = time.perf_counter()
    checked = audit()
    data = load()
    entries = read_json(config.LEDGER)["entries"] if config.LEDGER.exists() else []
    hours = sum(e.get("wall_seconds", 0) for e in entries) / 3600
    if any(e["status"] == "running" for e in entries) or hours >= 20:
        raise ValueError("先核对未结账会话和剩余GPU预算；不能清空历史账本")
    result = {"status": "passed", "gpu_calls": 0, "data": checked,
              "gpu_hours_used": hours, "gpu_hours_remaining": 20 - hours,
              "levels": {}, "requested_models": list(models)}
    for level in levels:
        key, _, _, method = level_for(level)
        result["levels"][key] = {}
        for model in models:
            cfg, train, dev, identity = config.binding_for(method, model, verify_weights=True)
            pretrained_card(model, cfg, True)
            tok = AutoTokenizer.from_pretrained(ROOT / cfg["model_directory"], local_files_only=True)
            groups = {"train_V1000": train, "dev_C140": dev,
                      "dev_R80": data["dev_repair_seeds"]}
            # 只检查冻结输入长度，不查看模型测试成绩，不据此调配置。
            for split in ("test_id", "test_ood"):
                groups[split + "_C140"] = data[split + "_verify"]
                groups[split + "_R80"] = data[split + "_repair_seeds"]
            lengths = {}
            with active(method):
                for name, rows in groups.items():
                    counts = [len(feature(tok, grid_from_record(r), r["candidate_plan"],
                                          cfg["verify_source_tokens"])["input_ids"]) for r in rows]
                    lengths[name] = {"count": len(counts), "max_tokens": max(counts),
                                     "mean_tokens": sum(counts) / len(counts)}
            record = {"status": "passed", "method": method, "model": model,
                      "fingerprint": identity["fingerprint"], "dataset_sha256": sha256(MANIFEST),
                      "baseline_G": identity["baseline_G"]["training_fingerprint"],
                      "lengths": lengths, "gpu_calls": 0,
                      "verifier_updates": 750, "verifier_training_exposures": 3000,
                      "new_generator_training": False}
            write_json(ROOT / f"manifests/{method}/preflight_{model}.json", record)
            result["levels"][key][model] = record
    # 四个独立编码器/优化器末遍快照及一个原子写临时空间，按所选集合估计。
    parameters = {"t5_base": 109633158, "t5_small": 35333894,
                  "flan_t5_base": 109633158, "flan_t5_small": 35335878}
    required = (len(levels) * sum(parameters[m] for m in models)
                + max(parameters[m] for m in models)) * 12 + 1_000_000_000
    existing = sum(p.stat().st_size for level in levels
                   for p in (ROOT / f"checkpoints/{level_for(level)[3]}").rglob("*")
                   if p.is_file() and not p.is_symlink())
    free = shutil.disk_usage(ROOT).free
    if free + existing < required:
        raise ValueError(f"所选实验需预留约{required / 1e9:.2f}GB快照空间")
    result.update(storage_reserve_bytes=required, free_bytes=free,
                  cpu_wall_seconds=time.perf_counter() - started)
    write_json(ROOT / "results/verify_4level/preparation.json", result)
    return result
