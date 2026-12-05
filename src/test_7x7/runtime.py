"""7×7正式推理：同一6×6模型、同一开发偏置，结果单独保存。"""
from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
import time
from baseline.common.training_config import ROOT,read_json,write_json,sha256,digest
from baseline.common.data_schema import grid_from_record
from baseline.common.inference import Prediction,score_path
from baseline.common.training_helpers import seed_everything
from baseline import evaluation as base_eval
from test_7x7.data import load,SPLITS,MANIFEST
from baseline.records.data import canonical_row
from baseline.support.feedback import verification_report
from baseline.planning.protocol import actions_of
from improve_verify.pathwise_study import VARIANTS
from test_7x7.verifier import Verifier,TransferTrackerVerifier,decode_saved
from improve_repair.iterative_repair import experiment as repair_eval
from test_7x7 import config


def directory(stage,model,split,geometry=None,variant=None):
    result=config.RESULTS/stage/model/split
    if geometry is not None:result=result/geometry
    if variant is not None:result=result/variant
    return result

def rows_for(split):
    d=load(split);return d,*(d[split+'_'+k] for k in ('generate','verify','repair_seeds'))

def finalize(dest,binding,report):
    report['test_suite']='test_7x7';report['training_grid']=[6,6];report['evaluation_grid']=[7,7]
    report['new_training_updates']=0;report['new_calibration_records']=0;report['test_used_for_selection']=False
    report['fingerprint']=binding['fingerprint']
    report['case_files']={str(p.relative_to(dest)):sha256(p) for folder in ['cases','verification_cases'] for p in sorted((dest/folder).glob('*.json'))}
    write_json(dest/'summary.json',report);return report

def complete(dest,binding):
    config.frozen(dest/'binding.json',binding)
    if not (dest/'summary.json').exists():return None
    report=read_json(dest/'summary.json')
    if report['fingerprint']!=binding['fingerprint']:raise ValueError('迁移结果来源不符')
    for name,h in report['case_files'].items():
        if sha256(dest/name)!=h:raise ValueError('迁移逐例结果被修改')
    return report

def performance(start,*engines):
    import torch
    return {'seconds_this_session':time.perf_counter()-start,'actual_model_calls':sum(e.calls for e in engines),
            'cache_hits':sum(e.hits for e in engines),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'scope':'当前会话；含跨单错/双错可复用缓存，全成本另见项目账本'}

def baseline(model,split,device='cuda:0',min_free_gib=4.):
    cfg,gpath,_=config.model_source(model,'generate');vcfg,vpath,_=config.model_source(model,'verify')
    binding=config.binding('baseline',model,split);dest=directory('baseline',model,split)
    old=complete(dest,binding)
    if old is not None:return old
    data,_,_,_=rows_for(split)
    config.require_device(device,min_free_gib,cfg)
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from baseline.common.evaluation import Predictor
    from baseline.verifiers import PlainVerifier
    cache=config.RESULTS/'baseline'/model/'_cache'
    config.frozen(cache/'identity.json',{'weights':binding['weights'],'sources':binding['sources'],'recipe':binding['recipe']})
    with config.budget('baseline:'+model+':'+split,cfg) as budget:
        seed_everything(42);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        gt=AutoTokenizer.from_pretrained(gpath,local_files_only=True);vt=AutoTokenizer.from_pretrained(vpath,local_files_only=True)
        gn=AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to(device).eval()
        vn=AutoModelForSeq2SeqLM.from_pretrained(vpath,local_files_only=True).to(device).eval()
        g=Predictor(gn,gt,cfg,budget,cache/'generate');v=PlainVerifier(vn,vt,vcfg,budget,cache/'verify')
        report=base_eval.evaluate_with_predictors(model,cfg,data,split,g,v,dest,binding,save=True)
        from test_7x7.reporting import path_strata
        report['transfer_strata']=path_strata(data[split+'_generate'],data[split+'_repair_seeds'],[read_json(p) for p in (dest/'cases').glob('*.json')],cfg)
        report['performance']=performance(start,g,v)
        result=finalize(dest,binding,report)
    return result

def base_cases(model,split):
    dest=directory('baseline',model,split);binding=config.binding('baseline',model,split)
    if complete(dest,binding) is None:raise ValueError('先完成对应模型的7×7 baseline测试')
    return dest,{p.stem:read_json(p) for p in (dest/'cases').glob('*.json')}

def verification_rows(model,split):
    _,G,C,_=rows_for(split);base,cases=base_cases(model,split)
    rows=[]
    for panel,group in [('C140',C),('G60',G)]:
        for row in group:
            if panel=='G60':row=canonical_row({**row,'task':'VERIFY','candidate_plan':actions_of(cases[row['sample_id']]['initial']['text'])})
            rows.append({'panel':panel,'row':row})
    return rows,{'baseline_summary':sha256(base/'summary.json')}

def run_raw(model,split,network,geometry,device,min_free_gib):
    records,inputs=verification_rows(model,split)
    binding=config.binding('verify',model,split,geometry,network,inputs)
    dest=directory('verify_raw',model,split,geometry,network)
    old=complete(dest,binding)
    if old is None:
        cfg,path,identity=config.model_source(model,network);config.require_device(device,min_free_gib,cfg)
        import torch
        from transformers import AutoTokenizer
        from improve_verify.coordinate_heads.model import MultitaskVerifier
        cache=config.RESULTS/'verify_raw'/model/'_cache'/geometry/network
        with config.budget('verify:'+model+':'+split+':'+network+':'+geometry,cfg) as budget:
            seed_everything(42);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
            cls=TransferTrackerVerifier if network=='tracker' else MultitaskVerifier
            net=cls.from_pretrained(path,local_files_only=True).to(device).eval()
            verify=Verifier(net,tok,cfg,network,geometry,identity=identity,budget=budget,cache=cache)
            for i,item in enumerate(records,1):
                row=item['row'];target=dest/'cases'/(row['sample_id']+'.json')
                if target.exists():
                    saved=read_json(target)
                    if saved['fingerprint']!=binding['fingerprint'] or saved['row_digest']!=digest(row):raise ValueError('7×7断点来源不符')
                    continue
                prediction,detail=verify(grid_from_record(row),row['candidate_plan'])
                write_json(target,{'fingerprint':binding['fingerprint'],'row_digest':digest(row),'sample_id':row['sample_id'],
                                   'panel':item['panel'],'prediction':asdict(prediction),'detail':detail})
                if i%20==0:print(f'7x7 verify {model} {split} {network} {geometry}: {i}/200',flush=True)
            finalize(dest,binding,{'count':200,'network':network,'performance':performance(start,verify)})
    return records,{r['row']['sample_id']:read_json(dest/'cases'/(r['row']['sample_id']+'.json')) for r in records},binding

def verify(model,split,geometry='size_aware',device='cuda:0',min_free_gib=4.):
    from test_7x7.reporting import verification_report_for
    networks={}
    for network in ('tracker','no_tracker'):
        networks[network]=run_raw(model,split,network,geometry,device,min_free_gib)
    result={}
    for variant,setting in VARIANTS.items():
        records,raw,rawbinding=networks[setting.network]
        biases,calibration=config.calibration_for(model,setting.network)
        if not setting.calibrated:biases=[0.]*4
        binding=config.binding('verify',model,split,geometry,variant,{'raw':rawbinding['fingerprint'],'calibration':calibration,'biases':biases})
        dest=directory('verify',model,split,geometry,variant);old=complete(dest,binding)
        if old is not None:result[variant]=old;continue
        cases=[]
        for item in records:
            row=item['row'];value=decode_saved(raw[row['sample_id']],biases);value['fingerprint']=binding['fingerprint']
            write_json(dest/'cases'/(row['sample_id']+'.json'),value);cases.append(value)
        report=verification_report_for(model,split,variant,geometry,records,cases)
        report['calibration']={'fit_grid':[6,6],'fit_split':'dev','new_fit':False,'biases':biases,'source':calibration}
        result[variant]=finalize(dest,binding,report)
    return result

def repair_inputs(model,split,geometry,variant):
    review('verify',model,split,geometry,'main')
    _,G,C,R=rows_for(split);base,bcases=base_cases(model,split)
    dest=directory('verify',model,split,geometry,'main')
    summary=read_json(dest/'summary.json')
    vcases={p.stem:read_json(p) for p in (dest/'cases').glob('*.json')}
    if len(vcases)!=200:raise ValueError('需要7×7 main验证200条完成结果')
    originals={}
    for row in G+R:
        sid=row['sample_id'];v=vcases[sid]
        if v['row_digest']!=digest(row if row['task']!='GENERATE' else canonical_row({**row,'task':'VERIFY','candidate_plan':actions_of(bcases[sid]['initial']['text'])})):
            raise ValueError('原始G候选／C候选的验证来源不符')
        pred=Prediction(**bcases[sid]['initial']) if row['task']=='GENERATE' else Prediction(' '.join(row['candidate_plan']),0)
        trace,scoring=score_path(row,pred,72)
        originals[sid]={'sample_id':sid,'row_digest':digest(row),'initial':asdict(pred),'initial_scoring':scoring,'initial_success':trace.success,
            'executor_feedback':scoring['execution']['verification_label'],'self_verification':{'prediction':deepcopy(v['prediction']),
            'effective_label':v['prediction']['text'] if v['prediction']['failure'] is None else '', 'detail':deepcopy(v['detail'])}}
    fixed=[{'executor_feedback':row['target_text'],'self_verification':{'prediction':vcases[row['sample_id']]['prediction'],
             'effective_label':vcases[row['sample_id']]['prediction']['text'] if vcases[row['sample_id']]['prediction']['failure'] is None else '',
             'detail':vcases[row['sample_id']]['detail']}} for row in C]
    from improve_repair.iterative_repair.source import collision_report
    source={'panels':{p:{'verification':verification_report([originals[r['sample_id']] for r in group])} for p,group in [('generated',G),('controlled_repair',R)]},
            'fixed_verification':verification_report(fixed),'verification_all_candidates':verification_report(fixed+[originals[r['sample_id']] for r in G]),
            'real_collision_verification':collision_report(G,originals)}
    binding=config.binding('repair',model,split,geometry,variant,{'baseline_summary':sha256(base/'summary.json'),'verification_summary':sha256(dest/'summary.json')})
    return G,R,originals,source,binding

def repair(model,split,variant,geometry='size_aware',device='cuda:0',min_free_gib=4.):
    G,R,originals,source,binding=repair_inputs(model,split,geometry,variant)
    dest=directory('repair',model,split,geometry,variant);old=complete(dest,binding)
    if old is not None:return old
    cfg,gpath,gb=config.model_source(model,'generate');vcfg,vpath,vb=config.model_source(model,'tracker')
    biases,calibration=config.calibration_for(model,'tracker');config.require_device(device,min_free_gib,cfg)
    import torch
    from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
    from improve_repair.iterative_repair.predictor import RepairPredictor
    cache=config.RESULTS/'repair'/model/'_cache'/geometry
    # Same frozen G/V, independent of split and candidate budget. Each request includes beam count.
    cache_identity={'G':gb,'V':vb,'geometry':geometry,'calibration':calibration,'sources':binding['sources']}
    config.frozen(cache/'identity.json',cache_identity)
    with config.budget('repair:'+model+':'+split+':'+variant+':'+geometry,cfg) as budget:
        seed_everything(42);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        gt=AutoTokenizer.from_pretrained(gpath,local_files_only=True);gn=AutoModelForSeq2SeqLM.from_pretrained(gpath,local_files_only=True).to(device).eval()
        predict=RepairPredictor(gn,gt,digest(cache_identity),cache/'generate',budget,512,256)
        vt=AutoTokenizer.from_pretrained(vpath,local_files_only=True);vn=TransferTrackerVerifier.from_pretrained(vpath,local_files_only=True).to(device).eval()
        v=Verifier(vn,vt,vcfg,'tracker',geometry,biases,vb,budget,cache/'verify')
        cases=[]
        for i,row in enumerate(G+R,1):
            target=dest/'cases'/(row['sample_id']+'.json')
            if target.exists():
                case=read_json(target)
                if case['row_digest']!=digest(row) or case.get('test_binding')!=binding['fingerprint']:raise ValueError('修复断点身份不符')
            else:
                case=repair_eval.build_case(row,originals[row['sample_id']],variant,predict,v)
                case['test_binding']=binding['fingerprint'];write_json(target,case)
            cases.append(case)
            if i%10==0:print(f'7x7 repair {model} {split} {geometry} {variant}: {i}/140',flush=True)
        report=repair_eval.report_for(model,split,variant,cfg,binding,G,R,cases,source)
        report['checkpoint_policy']='frozen_6x6_G_and_pathwise_main_no_7x7_fit'
        from test_7x7.reporting import path_strata
        report['transfer_strata']=path_strata(G,R,cases,cfg)
        report['geometry']=geometry;report['performance']=performance(start,predict,v)
        return finalize(dest,binding,report)


def review(stage,model,split,geometry='size_aware',variant=None):
    """仅CPU重放，绝不在缺失来源时回退神经推理。"""
    def forbid(*args,**kwargs):raise AssertionError('CPU review不得调用模型')
    _,G,C,R=rows_for(split)
    if stage=='baseline':
        cfg,_,_=config.model_source(model,'generate');binding=config.binding(stage,model,split)
        dest=directory(stage,model,split);actual=complete(dest,binding)
        if actual is None:raise ValueError('baseline未完成')
        expected=base_eval.evaluate_with_predictors(model,cfg,load(split),split,forbid,forbid,dest,binding,save=False)
        from test_7x7.reporting import path_strata
        expected['transfer_strata']=path_strata(G,R,[read_json(p) for p in (dest/'cases').glob('*.json')],cfg)
    elif stage=='verify':
        from test_7x7.reporting import verification_report_for
        setting=VARIANTS[variant];records,inputs=verification_rows(model,split)
        rawbinding=config.binding('verify',model,split,geometry,setting.network,inputs)
        rawdest=directory('verify_raw',model,split,geometry,setting.network)
        if complete(rawdest,rawbinding) is None:raise ValueError('原分数未完成')
        biases,calibration=config.calibration_for(model,setting.network)
        if not setting.calibrated:biases=[0.]*4
        binding=config.binding(stage,model,split,geometry,variant,{'raw':rawbinding['fingerprint'],'calibration':calibration,'biases':biases})
        dest=directory(stage,model,split,geometry,variant);actual=complete(dest,binding)
        if actual is None:raise ValueError('verify未完成')
        cases=[]
        for item in records:
            sid=item['row']['sample_id'];raw=read_json(rawdest/'cases'/(sid+'.json'))
            if raw['row_digest']!=digest(item['row']) or raw['fingerprint']!=rawbinding['fingerprint']:raise ValueError('验证输入哈希变化')
            if raw['detail'].get('executor_used') is not False:raise ValueError('原分数不是模型预测')
            if raw['prediction']['failure'] is None:
                from improve_verify.pathwise_tracker.calibration import decode
                tags,text=decode(raw['detail']['raw_probabilities'],[0.]*4)
                if tags!=raw['detail']['tags'] or text!=raw['prediction']['text']:raise ValueError('原始神经概率与标签不符')
            expected_case=decode_saved(raw,biases);expected_case['fingerprint']=binding['fingerprint']
            saved=read_json(dest/'cases'/(sid+'.json'))
            if expected_case!=saved:raise ValueError('冻结偏置解码重放不符')
            cases.append(saved)
        expected=verification_report_for(model,split,variant,geometry,records,cases)
        expected['calibration']={'fit_grid':[6,6],'fit_split':'dev','new_fit':False,'biases':biases,'source':calibration}
    elif stage=='repair':
        G,R,originals,source,binding=repair_inputs(model,split,geometry,variant)
        dest=directory(stage,model,split,geometry,variant);actual=complete(dest,binding)
        if actual is None:raise ValueError('repair未完成')
        cases=[]
        for row in G+R:
            saved=read_json(dest/'cases'/(row['sample_id']+'.json'));pending=[];queue=[]
            for route in saved['routes'].values():
                for rnd in route['rounds']:
                    pool=[route['candidates'][i] for i in rnd['candidate_indices']]
                    if rnd['request']:
                        prefix=rnd['detail']['prefix']
                        suffixes=[Prediction(' '.join(c['prediction']['text'].split()[len(prefix):]),c['prediction']['generated_tokens'],c['prediction']['failure']) for c in pool]
                        pending.append((rnd['request'],suffixes))
                    queue.extend(c for c in pool if c['prediction']['failure'] is None)
            def predict(prompt,**kwargs):
                request,outputs=pending.pop(0)
                if request['prompt']!=prompt or request['options']!=kwargs:raise ValueError('生成请求重放不同')
                return outputs
            def verify(grid,text):
                c=queue.pop(0)
                if c['prediction']['text']!=text:raise ValueError('新候选验证顺序不符')
                return Prediction(**c['verification']['prediction']),c['verification']['detail']
            rebuilt=repair_eval.build_case(row,originals[row['sample_id']],variant,predict,verify)
            rebuilt['test_binding']=binding['fingerprint']
            if pending or queue or rebuilt!=saved:raise ValueError('轮次/候选/选择/执行评分重放不同')
            cases.append(rebuilt)
        cfg,_,_=config.model_source(model,'generate')
        expected=repair_eval.report_for(model,split,variant,cfg,binding,G,R,cases,source)
        from test_7x7.reporting import path_strata
        expected['transfer_strata']=path_strata(G,R,cases,cfg)
        expected['checkpoint_policy']='frozen_6x6_G_and_pathwise_main_no_7x7_fit';expected['geometry']=geometry
    else:raise ValueError('未知review阶段')
    extra={'performance','case_files','test_suite','training_grid','evaluation_grid','new_training_updates','new_calibration_records','test_used_for_selection','fingerprint'}
    if {k:v for k,v in expected.items() if k not in extra}!={k:v for k,v in actual.items() if k not in extra}:raise ValueError('7×7汇总重放不同')
    result={'status':'passed','stage':stage,'model':model,'split':split,'geometry':geometry,'variant':variant,'gpu_calls':0}
    write_json(dest/'review.json',result);return result
