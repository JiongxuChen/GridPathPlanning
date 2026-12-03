"""当前公开版只依赖v3；迁移不改变固定数据与预算。"""
from pathlib import Path
import json
import pytest
from gridpath.baselines.layout import PROJECT


def test_current_release_has_only_versioned_result_directories():
    roots=[p for p in (PROJECT/'results').iterdir() if p.is_dir()]
    assert roots and all(not p.is_symlink() for p in roots)
    assert all(p.name=='v3' or p.name.endswith('_v3') for p in roots)
    assert not (PROJECT/'results/improvements').exists()
    assert not (PROJECT/'data/v2').exists()
    assert not (PROJECT/'data/v1').exists()


def test_all_training_configurations_and_source_registries_resolve():
    from gridpath.baseline_v3 import config as baseline
    from gridpath.verify_levels import config as levels
    from gridpath.coordinate_verifier import config as coordinate
    from gridpath.verify_multitask_tracker import config as tracker
    from gridpath.verify_multitask_calibrated import config as calibrated
    from gridpath.verify_set import config as sets
    from gridpath.verify_v3 import config as verifier
    from gridpath.multitask_study_v3 import public_view
    from gridpath.multitask_study import config as study,DEFAULT_VARIANTS
    modules=(baseline,levels,coordinate,tracker,calibrated,sets)
    for module in modules:
        paths=module.source_files('v3') if module is baseline else module.source_files()
        assert all(p.is_file() for p in paths),[str(p) for p in paths if not p.is_file()]
    for model in baseline.model_keys():
        assert baseline.config_for('v3',model,'generate')['max_updates']==2250
        assert baseline.config_for('v3',model,'verify')['max_updates']==750
        for method in ('format','state','relation','rule_facts'):
            assert levels.config_for(method,model)['max_updates']==750
        assert coordinate.config_for('multitask',model)['max_updates']==750
    with public_view():
        for variant in DEFAULT_VARIANTS:
            cfg=study.config_for(variant,'t5_base')
            assert cfg['max_updates']==750
            assert cfg['run_directory'].startswith('checkpoints/improvement_verify_')


@pytest.mark.parametrize('family',['format','multitask'])
def test_shared_training_adapters_patch_current_engine_and_restore(family):
    from gridpath.baseline_v3 import training,evaluation
    from gridpath.experiments import training as common_training,evaluation as common_evaluation
    assert common_training is training and common_evaluation is evaluation
    if family=='format':
        from gridpath.verify_levels.runtime import active
        from gridpath.verify_levels.config import binding_for
    else:
        from gridpath.coordinate_verifier.runtime import active
        from gridpath.coordinate_verifier.config import binding_for
    original=training.binding_for
    with active(family):
        assert training.binding_for is binding_for
    assert training.binding_for is original


def test_frozen_data_matches_the_construction_manifest():
    from gridpath.baseline_v3.data import audit
    report=audit()
    assert report['train_records']==4000
    assert report['independent_samples_per_split']==200
    assert all(p['hard']==30 and p['repair_denominator']==80 for p in report['panels'].values())


def test_repair_recipes_and_dependencies_use_current_paths():
    from gridpath.repair_first_action_v3 import experiment as first
    from gridpath.repair_candidaterank_after_multitask_v3 import experiment as multi
    from gridpath.repair_candidaterank_after_relationset_v3 import experiment as relation
    from gridpath.repair_iterative_after_multitask_pathwise_v3 import experiment as iterative
    for module in (first,multi,relation,iterative):
        assert module.recipe()['new_training_updates']==0
        assert all((PROJECT/p).is_file() for p in module.sources())
