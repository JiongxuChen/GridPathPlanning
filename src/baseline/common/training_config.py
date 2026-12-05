"""统一IO、哈希与当前四模型注册；不包含历史实验调度。"""
import hashlib
import json
from pathlib import Path
import yaml

from baseline.support.layout import WorkspacePath,resolve_artifact,original_source_sha
ROOT = WorkspacePath(next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file()))


_LARGE_HASHES={}
def sha256(path):
    physical=resolve_artifact(path)
    stat=physical.stat()
    key=(str(physical),stat.st_size,stat.st_mtime_ns)
    if stat.st_size>16000000 and key in _LARGE_HASHES:return _LARGE_HASHES[key]
    h = hashlib.sha256()
    with resolve_artifact(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    value=h.hexdigest()
    if stat.st_size>16000000:_LARGE_HASHES[key]=value
    return value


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
