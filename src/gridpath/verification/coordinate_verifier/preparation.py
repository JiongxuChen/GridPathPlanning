"""CPU检查冻结数据、辅助标签、输入长度、磁盘及共享GPU预算。"""
import shutil
import time
from ..data_schema import grid_from_record
from ..experiments.data import ROOT, MANIFEST, audit, load
from ..training_config import read_json, write_json, sha256
from ..planning import protocol
from . import METHOD, method_for
from . import config
from .runtime import active


def prepare(variants, models):
    from transformers import AutoTokenizer
    began = time.perf_counter()
    data_audit, data = audit(), load()
    entries = read_json(config.LEDGER)["entries"] if config.LEDGER.exists() else []
    hours = sum(e.get("wall_seconds", 0) for e in entries) / 3600
    if any(e["status"] == "running" for e in entries) or hours >= 20:
        raise ValueError("先核对未结账会话与剩余GPU预算，不得清空历史")
    result = {"status": "passed", "gpu_calls": 0, "data": data_audit, "gpu_hours_used": hours,
              "gpu_hours_remaining": 20 - hours, "requested_models": list(models), "methods": {}}
    for variant in variants:
        method = method_for(variant)
        result["methods"][method] = {}
        for model in models:
            cfg, train, dev, identity = config.binding_for(method, model, verify_weights=True)
            tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model_directory"], local_files_only=True)
            groups = {"train_V1000": train, "dev_C140": dev, "dev_R80": data["dev_repair_seeds"]}
            for split in ("test_id", "test_ood"):
                for role in ("verify", "repair_seeds"):
                    groups[split + "_" + role] = data[split + "_" + role]
            lengths = {}
            with active(method):
                for name, rows in groups.items():
                    features = [protocol.feature(tokenizer, grid_from_record(r), r["candidate_plan"],
                                                  cfg["verify_source_tokens"], r["trace_labels"]) for r in rows]
                    counts = [len(f["input_ids"]) for f in features]
                    lengths[name] = {"count": len(rows), "max_tokens": max(counts),
                                     "auxiliary_positions": sum(sum(x != -100 for x in f["row_labels"]) for f in features)}
            result["methods"][method][model] = {"fingerprint": identity["fingerprint"], "lengths": lengths,
                "dataset_sha256": sha256(MANIFEST), "baseline_G": identity["baseline_G"]["training_fingerprint"],
                "updates": 750, "training_exposures": 3000, "new_records": 0,
                "auxiliary_weight": cfg["auxiliary_weight"], "new_generator_training": False}
    parameters = {"t5_base": 109657750, "t5_small": 35350294,
                  "flan_t5_base": 109657750, "flan_t5_small": 35352278}
    reserve = (len(variants) * sum(parameters[m] for m in models) + max(parameters[m] for m in models)) * 12 + 1_000_000_000
    free = shutil.disk_usage(ROOT).free
    existing = sum(p.stat().st_size for variant in variants
                   for p in (ROOT / f"checkpoints/{method_for(variant)}").rglob("*")
                   if p.is_file() and not p.is_symlink())
    if free + existing < reserve:
        raise ValueError(f"需要预留约{reserve / 1e9:.2f}GB快照空间")
    result.update(storage_reserve_bytes=reserve, free_bytes=free, cpu_wall_seconds=time.perf_counter() - began)
    write_json(ROOT / f"results/{METHOD}/preparation.json", result)
    return result
