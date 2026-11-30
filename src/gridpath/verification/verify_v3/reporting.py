"""只在同一v3候选上比较，逐例保证共用G与执行器修复不变。"""
import csv
import io
from ..baseline_v3.data import ROOT
from ..training_config import read_json,write_json
from . import method_for


def verify_pair(baseline_directory,current_directory):
    for folder in ('cases','verification_cases'):
        a={p.name for p in (baseline_directory/folder).glob('*.json')}
        b={p.name for p in (current_directory/folder).glob('*.json')}
        if a!=b or len(a)!=140:raise ValueError('v3配对需相同G60+C-invalid80及完整C140逐例集合')
        for name in sorted(a):
            x,y=(read_json(d/folder/name) for d in (baseline_directory,current_directory))
            if x['row_digest']!=y['row_digest'] or x['executor_feedback']!=y['executor_feedback']:
                raise ValueError('v3配对样本/真值不同：'+name)
            if folder=='cases' and (x['initial']!=y['initial'] or
                 any(x['outcomes'][k]!=y['outcomes'][k] for k in ('executor_prompt','executor_prefix'))):
                raise ValueError('v3共用G或执行器反馈修复发生变化：'+name)


def compare(methods,models,split):
    items=[method_for(m) for m in methods]
    if not items or len({i.family for i in items})!=1:raise ValueError('每次比较同一方法族')
    reports={};family=items[0].family
    for method in ['v3']+[i.name for i in items]:
        reports[method]={}
        for model in models:
            directory=ROOT/f'results/{method}/{model}/{split}'
            r=read_json(directory/'summary.json')
            if (r['method'],r['model'],r['split'])!=(method,model,split):raise ValueError('比较报告身份不一致')
            if r['panel_sizes']['fixed_verification']!=140 or r['panel_sizes']['controlled_repair_candidates']!=80:
                raise ValueError('不得混入v2 V80/R60协议')
            if method!='v3':verify_pair(ROOT/f'results/v3/{model}/{split}',directory)
            reports[method][model]=r
    # 可选参考仅来自v3，不读取v2/其他数据分配下的旧结果。
    optional={}
    if family=='multitask':
        for model in models:
            path=ROOT/f'results/improvement_verify_format_v3/{model}/{split}/summary.json'
            if path.exists():
                verify_pair(ROOT/f'results/v3/{model}/{split}',path.parent)
                optional[model]=read_json(path)
        if {i.key for i in items}=={'multitask','no_aux'}:
            from .config import config_for
            for model in models:
                a,b=(config_for(i.name,model) for i in items)
                exclude={'method','run_directory','source_training_method','auxiliary_weight'}
                if {k:v for k,v in a.items() if k not in exclude}!={k:v for k,v in b.items() if k not in exclude}:
                    raise ValueError('同结构消融只能改变辅助权重及来源身份')
    result={'baseline':'v3','methods':[i.name for i in items],'requested_models':list(models),'split':split,
            'same_G_and_executor_outputs':True,'model_or_variant_selected_on_test':False,
            'test_status':'开发评价' if split=='dev' else '固定已使用测试的配对评价，不宣称新盲测',
            'weight_policy':'继承v2同方法三遍末权重，v3独立重新评价','reports':reports,'optional_format_reference':optional}
    if family=='multitask':result['ablation']='相同结构和主损失，分别三遍训练，辅助坐标权重0.5与0；只评所选消融，不用测试选赢家'
    out=ROOT/('results/verify_4level_v3' if family=='4level' else 'results/improvement_verify_multitask_v3')
    write_json(out/f'comparison_{split}.json',result)
    paths,verification,coordinates=[],[],[]
    export={**reports}
    if optional:export['improvement_verify_format_v3']=optional
    for method,models_report in export.items():
        for model,r in models_report.items():
            for panel,body in r['panels'].items():
                paths.append({'method':method,'model':model,'panel':panel,'verifier':'offline_scoring','repair':'direct',**body['direct']})
                for verifier,route in body['feedback_routes'].items():
                    for repair,scores in route['repairs'].items():paths.append({'method':method,'model':model,'panel':panel,'verifier':verifier,'repair':repair,**scores})
                for verifier,scores in body['verification'].items():verification.append({'method':method,'model':model,'panel':panel,'verifier':verifier,**scores})
            for panel,key in [('fixed_C140','fixed_verification'),('all_candidates','verification_all_candidates')]:
                for verifier,scores in r[key].items():verification.append({'method':method,'model':model,'panel':panel,'verifier':verifier,**scores})
            for panel,scores in r.get('auxiliary_coordinate_metrics',{}).items():coordinates.append({'method':method,'model':model,'panel':panel,**scores})
    for name,rows in [('metrics',paths),('verification',verification),('coordinates',coordinates)]:
        if not rows:continue
        columns=['method','model','panel']+([] if name=='coordinates' else ['verifier'])+(['repair'] if name=='metrics' else [])
        columns+=sorted({k for r in rows for k,v in r.items() if k not in columns and not isinstance(v,(dict,list))})
        stream=io.StringIO();writer=csv.DictWriter(stream,columns,extrasaction='ignore');writer.writeheader()
        for row in rows:writer.writerow({k:v for k,v in row.items() if k in columns})
        (out/f'comparison_{name}_{split}.csv').write_text(stream.getvalue())
    return {k:v for k,v in result.items() if k not in ('reports','optional_format_reference')}
