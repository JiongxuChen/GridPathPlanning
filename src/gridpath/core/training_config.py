"""统一IO、哈希与当前四模型注册；不包含历史实验调度。"""
import hashlib
import json
from pathlib import Path
import yaml

from .baselines.layout import WorkspacePath,resolve_artifact,original_source_sha
ROOT = WorkspacePath(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()))


def sha256(path):
    h = hashlib.sha256()
    with resolve_artifact(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_json(path):
    return json.loads(resolve_artifact(path).read_text(encoding="utf-8"))


def write_json(path, value):
    import os
    path = resolve_artifact(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def read_rows(path):
    return [json.loads(line) for line in resolve_artifact(path).read_text().splitlines() if line.strip()]


def model_keys():
    return ("t5_base", "t5_small", "flan_t5_base", "flan_t5_small")
