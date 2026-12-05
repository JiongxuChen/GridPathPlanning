"""主线物理路径解析；兼容标记不产生另一份实现或实验。"""
from pathlib import Path
import json
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
PATHS=json.loads((PROJECT/'manifests/runtime_paths.json').read_text())
def resolve_artifact(path):
    path=Path(path)
    try:key=path.relative_to(PROJECT).as_posix()
    except ValueError:return path
    for old,new in sorted(PATHS.items(),key=lambda v:-len(v[0])):
        if key==old or key.startswith(old+'/'):return PROJECT/(new+key[len(old):])
    return path
def identity_path(path):return Path(path).relative_to(PROJECT).as_posix()
class WorkspacePath(type(Path())):
    def __truediv__(self,key):return WorkspacePath(resolve_artifact(Path(self)/key))
def original_source_sha(path):
    import hashlib
    return hashlib.sha256(resolve_artifact(path).read_bytes()).hexdigest()
