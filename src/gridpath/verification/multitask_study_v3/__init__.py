"""v3主线对外命名；冻结后端ID与源码指纹保持不变。"""
from contextlib import contextmanager
from pathlib import Path
import yaml
from ..training_config import read_json

METHOD = 'improvement_verify_multitask_v3'
ROOT = next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())
STUDY = ROOT/'results/improvements'/METHOD
RECIPE = ROOT/f'configs/{METHOD}.yaml'


def validate_recipe():
    value = yaml.safe_load(RECIPE.read_text())
    expected = dict(version='gridpath.multitask_study.v3',method=METHOD,baseline='v3',
        primary_model='t5_base',implementation='gridpath.multitask_study',
        default_variants=['main','no_tracker','no_calibration','no_tracker_no_calibration'],
        frozen_backend_identity='preserved',training_records=4000,max_epochs=3)
    if value != expected:
        raise ValueError('v3对外命名固定；已有训练与校准身份不重写')
    return value


@contextmanager
def public_view():
    """仅切换展示名称和汇总目的地，不改变绑定配置或实际模型ID。"""
    from .. import multitask_study as namespace
    from ..multitask_study import config,reporting,cli
    validate_recipe()
    changes=[(namespace,'METHOD',METHOD),(config,'STUDY',STUDY),
             (reporting,'METHOD',METHOD),(reporting,'STUDY',STUDY),(cli,'METHOD',METHOD)]
    original=[(m,k,getattr(m,k)) for m,k,_ in changes]
    try:
        for m,k,v in changes:setattr(m,k,v)
        yield
    finally:
        for m,k,v in reversed(original):setattr(m,k,v)


def main():
    from ..multitask_study.cli import main as backend_main
    with public_view():backend_main()
