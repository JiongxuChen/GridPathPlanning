"""仅CPU修正已保存的辅助统计，保留全部神经预测与核心评价。"""
from copy import deepcopy
from baseline.common.training_config import ROOT,read_json,write_json,sha256,digest
from improve_verify.pathwise_study import VARIANTS
from test_7x7 import config,runtime,reporting


def refresh_metrics(models,splits,geometry):
    """只接受正确统计或已知的行列计数翻倍；未知差异立即停止。"""
    plans=[];repairs=[]
    for model in models:
        for split in splits:
            records,_=runtime.verification_rows(model,split)
            changed=False
            for variant in VARIANTS:
                dest=runtime.directory('verify',model,split,geometry,variant)
                binding=read_json(dest/'binding.json');old=runtime.complete(dest,binding)
                cases=[read_json(dest/'cases'/(x['row']['sample_id']+'.json')) for x in records]
                expected=reporting.verification_report_for(model,split,variant,geometry,records,cases)
                new=deepcopy(old)
                for key in ('coordinate_diagnostics','state_diagnostics'):new[key]=expected[key]
                doubled=deepcopy(new)
                for key in ('coordinate_diagnostics','state_diagnostics'):
                    doubled[key]=deepcopy(new[key])
                    for panel,values in doubled[key].items():
                        for field in ('row_correct','col_correct','row_accuracy','col_accuracy'):
                            if values.get(field) is not None:values[field]*=2
                if old!=new and old!=doubled:raise ValueError('辅助统计存在非预期差异：'+str(dest))
                plans.append((dest,binding,old,new));changed=changed or old!=new
            if changed:
                base=runtime.directory('baseline',model,split)
                main=runtime.directory('verify',model,split,geometry,'main')
                for variant in ('single3','single6','iterative3'):
                    dest=runtime.directory('repair',model,split,geometry,variant)
                    if not (dest/'summary.json').exists():continue
                    expected=config.binding('repair',model,split,geometry,variant,
                        {'baseline_summary':sha256(base/'summary.json'),'verification_summary':sha256(main/'summary.json')})
                    old=runtime.complete(dest,expected)
                    for file in (dest/'cases').glob('*.json'):
                        if read_json(file)['test_binding']!=expected['fingerprint']:raise ValueError('修复来源不符')
                    repairs.append((model,split,variant,dest,old))
    changes=[]
    for dest,binding,old,new in plans:
        if old==new:continue
        before=sha256(dest/'summary.json');runtime.finalize(dest,binding,new)
        changes.append({'path':str((dest/'summary.json').relative_to(ROOT)),'before':before,'after':sha256(dest/'summary.json')})
    for model,split,variant,dest,old in repairs:
        _,_,_,_,binding=runtime.repair_inputs(model,split,geometry,variant)
        for file in (dest/'cases').glob('*.json'):
            case=read_json(file);original=digest({k:v for k,v in case.items() if k!='test_binding'})
            case['test_binding']=binding['fingerprint'];write_json(file,case)
            assert digest({k:v for k,v in read_json(file).items() if k!='test_binding'})==original
        write_json(dest/'binding.json',binding)
        before=sha256(dest/'summary.json');runtime.finalize(dest,binding,old)
        changes.append({'path':str((dest/'summary.json').relative_to(ROOT)),'before':before,'after':sha256(dest/'summary.json'),'change':'仅更新验证汇总来源及逐例绑定，预测和评价不变'})
    if changes:
        path=ROOT/'manifests/test_7x7/metrics_refresh.json'
        receipt=read_json(path) if path.exists() else {'purpose':'修正辅助坐标单次计数','gpu_calls':0,'training_updates':0,'prediction_values_changed':False,'changes':[]}
        receipt['changes'].extend(changes);write_json(path,receipt)
    return {'status':'refreshed' if changes else 'already_current','changed_summaries':len(changes),'gpu_calls':0}
