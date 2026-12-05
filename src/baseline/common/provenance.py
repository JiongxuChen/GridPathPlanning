"""纯命名迁移的显式兼容记录；不改写原训练或预测身份。"""
import hashlib,json
from functools import lru_cache
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
RECEIPT=ROOT/'manifests/mainline_imports.json'
REGISTER_ORIGINS=None
REGISTER_SOURCES=None
COLLECT={}
def hashed(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
@lru_cache(maxsize=4)
def _receipt(name,mtime,size):
    value=json.loads(Path(name).read_text())
    if value.get('fingerprint')!=hashed({k:v for k,v in value.items() if k!='fingerprint'}):raise ValueError('来源迁移清单哈希不符')
    return value
def artifact(key,current):
    if REGISTER_ORIGINS is not None:
        original=REGISTER_ORIGINS[key]
        COLLECT[key]={'accepted_current':hashed(current),'original':original}
        return original
    if not RECEIPT.exists():return current
    stat=RECEIPT.stat()
    values=_receipt(str(RECEIPT),stat.st_mtime_ns,stat.st_size)['artifacts']
    if key not in values:return current
    row=values[key]
    if row['accepted_current']!=hashed(current):raise ValueError('当前来源不符合已登记的纯迁移：'+key)
    return row['original']
def sources(key,current):
    return artifact('sources:'+key,current)
def dataset_identity(path):
    content=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return artifact('dataset',content)
def source_files():
    return sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'configs').rglob('*.yaml'))+sorted((ROOT/'scripts').rglob('*.py'))+sorted((ROOT/'scripts').rglob('*.sh'))
