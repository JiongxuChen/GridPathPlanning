"""仅CPU检查命令计划，不下载、不训练、不运行神经模型。"""
import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('public_baseline_entry',next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').is_file())/'scripts/baseline_v3.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)

def test_training_is_single_shared_training_then_frozen_source():
    commands=entry.commands('train',['t5_base','flan_t5_base'])
    assert len(commands)==2
    assert commands[0]==['bash','scripts/internal/run_phase4_v3.sh','weights','--source','fresh','--models','t5_base','flan_t5_base']
    assert commands[1]==['bash','scripts/internal/run_phase4_v3.sh','train','--models','t5_base','flan_t5_base']
    assert not any('evaluate' in c or 'test' in c for c in commands)

def test_evaluation_and_tests_only_use_current_protocol():
    for mode in ['evaluate','test']:
        assert entry.commands(mode,['t5_base'])==[['bash','scripts/internal/run_phase4_v3.sh',mode,'--models','t5_base']]
    assert '--split' in entry.commands('review',['t5_base'],'test_ood')[0]

@pytest.mark.parametrize('models',[[],['invalid'],['t5_base','t5_base']])
def test_invalid_model_sets_are_rejected(models):
    with pytest.raises(ValueError):entry.commands('train',models)
