"""物理分组、稳定导入与来源路径的CPU回归。"""
from pathlib import Path
import json
from gridpath import Grid
from gridpath.types import Grid as PublicGrid
from gridpath.baselines.layout import PROJECT,resolve_artifact

def test_stable_imports_keep_one_type_identity():
    import gridpath.types as types
    assert Grid is PublicGrid
    assert Path(types.__file__).parent.name=='core'

def test_grouped_source_and_script_registry_resolve_every_entry():
    layout=json.loads((PROJECT/'src/gridpath/layout.json').read_text())
    for name in layout['source_groups']:
        assert resolve_artifact(PROJECT/'src/gridpath'/name).exists(),name
    for name in layout['script_paths']:
        assert resolve_artifact(PROJECT/'scripts'/name).is_file(),name
