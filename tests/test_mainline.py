"""活动树只读取唯一数据协议；保存证据与迁移来源可核验。"""
from pathlib import Path
import json
from baseline import data
from improve_verify.pathwise_study import VARIANTS
from improve_repair.iterative_repair import VARIANTS as REPAIR
from baseline.common.format_prompt import render
from baseline.common.types import Grid

def test_unique_fixed_panels():
    report=data.audit()
    assert report['train_records']==4000
    assert all(p['G']==60 and p['C']==140 and p['repair_denominator']==80 for p in report['panels'].values())

def test_only_two_by_two_and_three_candidate_budgets():
    assert len(VARIANTS)==4
    assert REPAIR=={'single3':(1,3),'single6':(1,6),'iterative3':(2,3)}

def test_format_prompt_has_no_computed_geometry():
    text=render(Grid(6,6,frozenset({(0,1)}),(0,0),(0,2)),['right','right'])
    assert 'step 1 action right' in text
    assert all(x not in text for x in ['Unchecked','offsets','occupancy','From row'])


def test_source_layout_and_baseline_dependency_direction():
    """三个主线包与独立迁移包；主线不反向依赖迁移实验。"""
    import ast
    root = Path(__file__).resolve().parents[1]
    src = root / 'src'
    packages = {p.name for p in src.iterdir() if p.is_dir() and (p/'__init__.py').is_file()}
    assert packages == {'baseline', 'improve_verify', 'improve_repair', 'test_7x7'}
    assert not (src/'gridpath').exists()
    for path in (src/'baseline').rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                     else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            assert not any(n.split('.')[0] in {'improve_verify', 'improve_repair', 'test_7x7'} for n in names), path
    for package in ('improve_verify','improve_repair'):
        for path in (src/package).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                names = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                         else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                assert not any(n.split('.')[0]=='test_7x7' for n in names), path
