"""配对比较同一G候选、执行器分支；同时呈现C140/G60联合诊断。"""
import csv,io
from ..baseline_v3.data import ROOT
from ..training_config import read_json,write_json
from ..verify_v3.reporting import verify_pair
from . import METHOD,ABLATION,method_for


def compare(methods,models,split):
    methods=[method_for(m) for m in methods];reports={};optional=[]
    for name in ('improvement_verify_multitask_v3','improvement_verify_multitask_tracker_v3'):
        if all((ROOT/f'results/{name}/{m}/{split}/summary.json').exists() for m in models): optional.append(name)
    for method in ['v3']+optional+methods:
        reports[method]={}
        for model in models:
            directory=ROOT/f'results/{method}/{model}/{split}';r=read_json(directory/'summary.json')
            if (r['method'],r['model'],r['split'])!=(method,model,split):raise ValueError('比较身份不符')
            if r['panel_sizes']['fixed_verification']!=140 or r['panel_sizes']['controlled_repair_candidates']!=80:raise ValueError('必须使用v3分配')
            if method!='v3':verify_pair(ROOT/f'results/v3/{model}/{split}',directory)
            if method==ABLATION:
                source_dir=ROOT/f'results/improvement_verify_multitask_tracker_v3/{model}/{split}'
                for folder in ('cases','verification_cases'):
                    for p in (directory/folder).glob('*.json'):
                        a,b=read_json(source_dir/folder/p.name),read_json(p)
                        for field in ('effective_label','prediction'):
                            if a['self_verification'][field]!=b['self_verification'][field]:raise ValueError('零偏置未复现源诊断')
                        if 'outcomes' in a and a['outcomes']!=b['outcomes']:raise ValueError('零偏置未复现源四路修复')
            reports[method][model]=r
    out=ROOT/f'results/{METHOD}';rows=[];paths=[];coordinates=[]
    for method,models_report in reports.items():
        for model,r in models_report.items():
            groups={'fixed_C140':r['fixed_verification']['self'],
                    'generated_G60':r['panels']['generated']['verification']['self'],
                    'controlled_invalid80':r['panels']['controlled_repair']['verification']['self']}
            for panel,values in groups.items():rows.append({'method':method,'model':model,'panel':panel,**values})
            for panel,body in r['panels'].items():
                paths.append({'method':method,'model':model,'panel':panel,'verifier':'offline','repair':'direct',**body['direct']})
                for v,route in body['feedback_routes'].items():
                    for repair,values in route['repairs'].items():paths.append({'method':method,'model':model,'panel':panel,'verifier':v,'repair':repair,**values})
            for panel,values in r.get('auxiliary_coordinate_metrics',{}).items():coordinates.append({'method':method,'model':model,'panel':panel,**values})
    for name,records in (('verification',rows),('metrics',paths),('coordinates',coordinates)):
        fields=['method','model','panel']+sorted({k for r in records for k,v in r.items() if k not in ('method','model','panel') and not isinstance(v,(dict,list))})
        stream=io.StringIO();writer=csv.DictWriter(stream,fields,extrasaction='ignore');writer.writeheader()
        for r in records:writer.writerow({k:v for k,v in r.items() if k in fields})
        out.mkdir(parents=True,exist_ok=True);(out/f'comparison_{name}_{split}.csv').write_text(stream.getvalue())
    result={'baseline':'v3','methods':methods,'optional_source_methods':optional,'requested_models':list(models),
            'split':split,'same_G_and_executor_outputs':True,'reports':reports,
            'test_status':'开发评价' if split=='dev' else '已使用测试上的适应性研究评价，不是新盲测',
            'ablation':'完全相同冻结权重/输入/解码，仅比较dev拟合四个偏置与全零偏置；不重新训练，不测试选优'}
    write_json(out/f'comparison_{split}.json',result)
    return {k:v for k,v in result.items() if k!='reports'}
