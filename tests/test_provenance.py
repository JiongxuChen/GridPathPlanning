"""纯命名迁移的兼容身份只接受登记过的实际源码，独立复现不用旧绑定。"""
import json
import pytest
from baseline.common import provenance as p

def test_missing_receipt_is_a_fresh_identity(monkeypatch,tmp_path):
    monkeypatch.setattr(p,'RECEIPT',tmp_path/'none.json')
    current={'network':'fresh'}
    assert p.artifact('fresh',current) is current

def test_imported_identity_is_guarded_and_receipt_is_hashed(monkeypatch,tmp_path):
    path=tmp_path/'imports.json';monkeypatch.setattr(p,'RECEIPT',path)
    current={'sources':{'module.py':'current'}};original={'sources':{'old.py':'original'}}
    payload={'artifacts':{'model':{'accepted_current':p.hashed(current),'original':original}}}
    value={'fingerprint':p.hashed(payload),**payload};path.write_text(json.dumps(value))
    assert p.artifact('model',current)==original
    with pytest.raises(ValueError,match='纯迁移'):p.artifact('model',{'sources':{'module.py':'tampered'}})
    value['artifacts']['model']['original']={'changed':True};path.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='哈希'):p.artifact('model',current)
