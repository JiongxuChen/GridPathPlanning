"""模型状态与空间头的离线评价；不回填预测。"""
from dataclasses import asdict
from improve_verify.tracker_components.verification import Verifier

def state_metrics(rows,cases):
    """只在离线评分计算漂移；不回填任何神经预测。"""
    from improve_verify.coordinate_heads.targets import coordinate_targets
    from baseline.common.data_schema import grid_from_record
    by_id={c['sample_id']:c for c in cases};errors=[];decisive=[];missing=0;learned=None
    for row in rows:
        detail=by_id[row['sample_id']]['self_verification']['detail']
        learned=detail.get('learned_displacement_vectors',learned)
        pred=detail.get('continuous_coordinate_predictions')
        target=coordinate_targets(grid_from_record(row),row['candidate_plan'],row['trace_labels'])
        if pred is None:missing+=1;continue
        last=max(i for i,t in enumerate(row['trace_labels']) if t!=-100)
        for i,(r,c) in enumerate(zip(target['row_labels'],target['col_labels'],strict=True)):
            if r==-100:continue
            value=abs(pred[i][0]-(r-1))+abs(pred[i][1]-(c-1))
            errors.append(value)
            if i==last:decisive.append(value)
    return {'supervised_positions':len(errors),'mean_L1_coordinate_error':sum(errors)/len(errors) if errors else None,
            'decisive_positions':len(decisive),'decisive_mean_L1_error':sum(decisive)/len(decisive) if decisive else None,
            'missing_cases':missing,'action_order':['up','down','left','right','unknown'],
            'learned_displacement_vectors':learned,'truth_used_only_offline':True}

def evaluate_dev(network,tokenizer,rows,cfg,resource):
    from baseline.planning.verification import metrics
    from baseline.common.data_schema import grid_from_record
    from improve_verify.coordinate_heads.targets import coordinate_metrics
    verifier=Verifier(network,tokenizer,cfg,resource);predictions=[];cases=[]
    for row in rows:
        p,detail=verifier(grid_from_record(row),row['candidate_plan'])
        predictions.append({'sample_id':row['sample_id'],'prediction':asdict(p),'detail':detail})
        cases.append({'sample_id':row['sample_id'],'self_verification':{'detail':detail}})
    # binding_for固定前140=C140，后60=baseline G60派生；两组单独报告。
    panels={'C140':(rows[:140],predictions[:140],cases[:140]),
            'G60':(rows[140:],predictions[140:],cases[140:])}
    return {'count':len(rows),'metrics':metrics(rows,predictions),'predictions':predictions,
            'panels':{n:{'count':len(r),'metrics':metrics(r,p),'coordinate_metrics':coordinate_metrics(r,c),
                         'state_diagnostics':state_metrics(r,c),'spatial_auxiliary_diagnostics':spatial_metrics(r,c)} for n,(r,p,c) in panels.items() if r}}

def spatial_metrics(rows,cases):
    """空间头0.5阈值仅作离线诊断，最终判定仍为六类logits贪心首错。"""
    from improve_verify.coordinate_heads.targets import coordinate_targets
    from baseline.common.data_schema import grid_from_record
    by_id={c['sample_id']:c for c in cases}
    counts={k:dict(positive=0,negative=0,true_positive=0,true_negative=0,false_positive=0,false_negative=0,missing=0)
            for k in ('obstacle_pair','boundary')}
    def add(key,truth,probability):
        c=counts[key];c['positive' if truth else 'negative']+=1
        if probability is None:c['missing']+=1;return
        predicted=probability>=.5
        c[('true_' if predicted==bool(truth) else 'false_')+('positive' if predicted else 'negative')]+=1
    for row in rows:
        grid=grid_from_record(row);target=coordinate_targets(grid,row['candidate_plan'],row['trace_labels'])
        detail=by_id[row['sample_id']]['self_verification']['detail']
        b=detail.get('boundary_probabilities');o=detail.get('obstacle_match_probabilities')
        for i,(r,c) in enumerate(zip(target['row_labels'],target['col_labels'],strict=True)):
            if r==-100:continue
            point=(r-1,c-1)
            add('boundary',not (0<=point[0]<6 and 0<=point[1]<6),b[i] if b is not None else None)
            for j,obstacle in enumerate(sorted(grid.obstacles)):
                add('obstacle_pair',point==obstacle,o[i][j] if o is not None else None)
    for c in counts.values():
        n=c['positive']+c['negative']
        c.update(accuracy=(c['true_positive']+c['true_negative'])/n if n else None,
                 recall=c['true_positive']/c['positive'] if c['positive'] else None,
                 specificity=c['true_negative']/c['negative'] if c['negative'] else None)
    return {'heads':counts,'threshold':.5,'threshold_used_for_final_verdict':False,'truth_used_only_offline':True}
