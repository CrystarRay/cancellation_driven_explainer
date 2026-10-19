"""Independent extraction, development refit, cohort, nonlinear replay and metric audit."""
from datetime import datetime
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery';RESULTS=BASE/'results'
RUN=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('independent_statistics',BASE/'runs/tgat_cancellation_balance/audit.py')
stats=importlib.util.module_from_spec(spec);spec.loader.exec_module(stats)
load,sha,close=stats.load,stats.sha,stats.close
assert sha(BASE/'runs/tgat_cancellation_balance/audit.py')=='7e93531a97e131c72a16ec4ebbed165d79d396afde009d046515d0c6b738d6e0'


def extract(frozen,case):
    from sampling_cliff.history_prediction import _probe
    from sampling_cliff.gate_clock import capture_gate
    from sampling_cliff.path_direction import local_changes
    probe=_probe(case['probe']);old=capture_gate(frozen,probe,case['windows'],probe.crossing_outside_time)
    changes=local_changes(frozen,old,case['panel']);rows={};paths={}
    for event in case['panel']:
        delta=changes[event];sums=np.zeros((2,delta[0].shape[-1]));counts=[0,0];packets=[]
        for group in range(4):
            side=group//2
            for row,ids in enumerate(old['lower'][group]['ids']):
                top_event=0 if group%2==0 else int(old['root_ids'][side,row])
                if event not in ids or (group%2 and top_event in (0,event)):continue
                sums[side]+=delta[group][row].double().numpy();counts[side]+=1
                packets.append((group,row,f'{side}/root' if group%2==0 else f'{side}/event:{top_event}'))
        a,b=sums;norms=np.linalg.norm(sums,axis=1);den=float(np.sum(sums*sums))
        row={'score':float(2*max(a@b,0)/den) if den else 0.,'endpoint_sums':sums.tolist(),'counts':counts,
             'potential':float(2*np.prod(norms)/den) if den else 0.,'norms':norms.tolist(),
             'rotation_priority':float(2*np.prod(norms)*sum(norms)/den) if den else 0.}
        saved=case['events'][str(event)]
        for name in row:close(row[name],saved[name],atol=1e-11)
        close(saved['controls'][-1],2*min(counts)/sum(counts) if sum(counts) else 0)
        rows[str(event)]=row;paths[event]=packets
    candidates=[e for e in case['panel'] if case['events'][str(e)]['eligible'] and min(rows[str(e)]['norms'])>1e-12]
    chosen=min(candidates,key=lambda e:(-rows[str(e)]['rotation_priority'],e)) if candidates else None
    assert case['rotation_event']==chosen
    return probe,old,changes,paths


def replay_rotation(frozen,case,saved,prepared):
    from sampling_cliff import exact_cancellation as exact
    probe,old,changes,paths=prepared;event=case['rotation_event'];f=case['events'][str(event)]
    assert saved['event']==event and saved['focal_name']==f['focal_name']
    focal_side=int(f['focal_name'].split('/')[0]);other=1-focal_side
    assert saved['rotated_endpoint']==other
    from sampling_cliff.path_direction import local_changes
    # Reproduce the runner's single-event batch; extraction above intentionally
    # uses the full panel to reproduce the locked features. CPU float32 GEMM can
    # differ at ~1e-6 across these batch shapes. No tolerance is changed.
    packets=paths[event];delta=local_changes(frozen,old,[event])[event]
    sums=np.array(f['endpoint_sums']);target=sums[focal_side]/np.linalg.norm(sums[focal_side])
    selected=[(g,r) for g,r,_ in packets if g//2==other]
    matrix=np.stack([delta[g][r].double().numpy() for g,r in selected]);direction=matrix.sum(0);direction/=np.linalg.norm(direction)
    focal_values=[]
    for arm,sign in [('high',1),('low',-1)]:
        vector=direction-sign*target;den=vector@vector
        transform=np.eye(len(vector))-2*np.outer(vector,vector)/den if den>1e-24 else np.eye(len(vector))
        moved=matrix@transform
        close(matrix@matrix.T,moved@moved.T,atol=1e-10)
        context=saved['contexts'][arm];errors=context['errors']
        assert errors['gram_relative_error']<=1e-10 and errors['cast_norm_relative_error']<=1e-5
        assert errors['native_clamps']<=1e-5 and errors['unmasked_identity']<=1e-6
        close(moved.sum(0),errors['rotated_endpoint_sum'],atol=1e-10)
        changed=[x.clone() for x in delta]
        for (g,r),v in zip(selected,moved):changed[g][r]=torch.from_numpy(v.astype(np.float32))
        partitions=[]
        for is_complement in (False,True):
            partial=[torch.zeros_like(x) for x in delta]
            for g,r,name in packets:
                if (name==f['focal_name'])!=is_complement:partial[g][r]=changed[g][r]
            partitions.append(partial)
        for partial,key in zip(partitions+[changed],('dp','dc','da')):
            inputs=exact.route_inputs(frozen,old,event,partial)
            native=exact.native_clamped_score(frozen,probe,case['windows'],probe.crossing_outside_time,old,event,inputs)
            close(old['logit']-native,context['physical'][key],atol=1e-5)
        focal_values.append(context['physical']['dp']);stats.label(context['physical'])
        assert context['realized_geometry']['score']<1e-10 if arm=='low' else abs(context['realized_geometry']['score']-f['potential'])<1e-5
    close(focal_values[0],focal_values[1],atol=1e-6)
    close(saved['focal_effect_invariance_error'],abs(focal_values[0]-focal_values[1]))


def summary_mean(values):
    mean,interval=stats.mean_interval(values)
    return {'mean':mean,'bootstrap_95_interval':None if interval is None else interval.tolist(),'query_count':len(values)}


def main():
    from sampling_cliff.history_prediction import _load
    model=load(RESULTS/'tgat_history_coherence_models.json');locked=load(RESULTS/'tgat_history_coherence_lock.json')
    assert model['protocol_sha256']==locked['protocol_sha256']==sha(BASE/'PREREG_TGAT_HISTORY_COHERENCE.md')
    assert model['script_sha256']==sha(RUN/'experiment.py') and locked['model_sha256']==sha(RESULTS/'tgat_history_coherence_models.json')
    for p,digest in model['development_inputs_sha256'].items():assert sha(ROOT/p)==digest
    development=[];native_features=0
    for dataset in ('wikipedia','reddit'):
        _,_,frozen=_load(dataset)
        features=load(RESULTS/f'{dataset}_history_coherence_development_features.json')['cases']
        old=load(RESULTS/f'{dataset}_cancellation_condition_features.json')['cases']
        outcomes=load(RESULTS/f'{dataset}_cancellation_condition_outcomes.json')['cases'];scores=[]
        assert len(features)==len(old)==len(outcomes)==100
        for f,p,o in zip(features,old,outcomes):
            assert f['probe']==p['probe'] and f['windows']==p['windows'][0]
            assert f['probe']['target']['event_id']==o['target_event_id']
            extract(frozen,f);native_features+=1;rows=[]
            for e in f['panel']:
                r=f['events'][str(e)];prior=p['events'][str(e)]
                assert r['eligible']==prior['eligible'] and r['focal_name']==prior['focal_name']
                close(r['controls'][:4],prior['control_features'])
                if r['eligible']:
                    rows.append({**r,'label':stats.label(o['contexts']['old'][str(e)]['physical'])});scores.append(r['score'])
            development.append(rows)
        close(model['thresholds'][dataset],np.median(scores))
    for name,extra in [('baseline',False),('with_coherence',True)]:
        mean,scale,beta=stats.refit(development,extra);saved=model['models'][name]
        close(mean,saved['mean']);close(scale,saved['scale']);close(beta[0],saved['intercept']);close(beta[1:],saved['coefficients'])
    analysis={'datasets':{},'pooled_coherence_coefficient':model['models']['with_coherence']['coefficients'][-1]}
    for dataset in ('wikipedia','reddit'):
        _,_,frozen=_load(dataset);fp=RESULTS/f'{dataset}_history_coherence_features.json';source=load(fp)
        assert locked['datasets'][dataset]['features_sha256']==sha(fp)
        for relative,digest in source['provenance'].items():assert sha(ROOT/relative)==digest,relative
        support=load(RESULTS/f'{dataset}_balance_support_plans.json');selected=[]
        for line in gzip.open(RESULTS/f'{dataset}_balance_support_screened.jsonl.gz','rt'):
            r=json.loads(line);p=r['base_plan'];c=r['intervention_plan']
            if p is not None and c['selected'] is None and any(z['eligible'] for z in p['events'].values()):
                selected.append((r['screen_index'],p))
                if len(selected)==100:break
        assert len(selected)==len(source['cases'])==100
        assert source['ledger_indices']==[i for i,_ in selected]
        assert not {f['probe']['target']['event_id'] for f in source['cases']}&{c['probe']['target']['event_id'] for c in support['cases']}
        op=RESULTS/f'{dataset}_history_coherence_outcomes.json';out=load(op);smoke=load(RESULTS/f'{dataset}_history_coherence_smoke2.json')
        assert out['cases'][:2]==smoke['cases'] and len(out['cases'])==100
        for o in (out,smoke):
            assert o['lock_sha256']==sha(RESULTS/'tgat_history_coherence_lock.json')
            assert datetime.fromisoformat(o['started_at'])>datetime.fromisoformat(locked['created_at'])
        rows=[];rotation=[];groups={g:set() for g in ('low','high')};group_labels={g:[] for g in groups};eligible=panel=0
        rotation_raw={k:[] for k in ('high','low')}
        max_errors={}
        for index,(case,(_,plan),actual) in enumerate(zip(source['cases'],selected,out['cases'])):
            assert case['probe']==plan['probe'] and case['windows']==plan['windows'][0] and case['panel']==plan['panel']
            assert actual['target_event_id']==case['probe']['target']['event_id']
            prepared=extract(frozen,case);native_features+=1;query=[];panel+=len(case['panel'])
            for event in case['panel']:
                r=case['events'][str(event)];prior=plan['events'][str(event)]
                assert r['eligible']==prior['eligible'] and r['focal_name']==prior['focal_name'];close(r['controls'][:4],prior['control_features'])
                for name,m in model['models'].items():
                    x=np.array(r['controls']+([r['score']] if name=='with_coherence' else []))
                    logit=m['intercept']+((x-m['mean'])/m['scale'])@m['coefficients']
                    close(r['predictions'][name],1/(1+np.exp(-np.clip(logit,-35,35))))
                group='low' if r['score']<=model['thresholds'][dataset] else 'high';assert r['group']==group
                if not r['eligible']:assert str(event) not in actual['events'];continue
                eligible+=1;raw=actual['events'][str(event)];answer=stats.label(raw['physical'])
                for k,v in raw['errors'].items():
                    assert v<=(1e-6 if k=='unmasked' else 1e-5);max_errors[k]=max(max_errors.get(k,0),v)
                query.append({'label':answer,'score':r['score'],**r['predictions']})
                groups[group].add(index);group_labels[group].append(answer)
            assert query;rows.append(query)
            if case['rotation_event'] is None:assert actual['rotation'] is None
            else:
                replay_rotation(frozen,case,actual['rotation'],prepared)
                a={k:stats.label(v['physical']) for k,v in actual['rotation']['contexts'].items()}
                rotation.append(int(a['high'])-int(a['low']))
                for k in rotation_raw:rotation_raw[k].append(a[k])
        metrics={}
        for key in ('score','baseline','with_coherence'):
            value,interval=stats.auc_interval(rows,key)
            metrics[key]={'auroc':value,'bootstrap_95_interval':None if interval is None else interval.tolist()}
        brier={k:[float(np.mean([(r[k]-r['label'])**2 for r in q])) for q in rows] for k in ('baseline','with_coherence')}
        improvement=summary_mean([a-b for a,b in zip(brier['baseline'],brier['with_coherence'])])
        positive_queries=sum(any(r['label'] for r in q) for q in rows);raw=metrics['score']
        prediction_gate=(positive_queries>=10 and all(len(g)>=20 for g in groups.values()) and raw['auroc'] is not None and raw['auroc']>=.65 and raw['bootstrap_95_interval'][0]>.5 and improvement['bootstrap_95_interval'][0]>0 and analysis['pooled_coherence_coefficient']>0)
        rot=summary_mean(rotation);rotation_gate=len(rotation)>=30 and rot['mean']>=.05 and rot['bootstrap_95_interval'][0]>0
        analysis['datasets'][dataset]={'queries':100,'panel_events':panel,'eligible_events':eligible,'positive_queries':positive_queries,
            'qualified_events':sum(r['label'] for q in rows for r in q),'score_groups':{g:{'queries':len(groups[g]),'events':len(group_labels[g]),'qualification_rate':float(np.mean(group_labels[g])) if group_labels[g] else None} for g in groups},
            'auroc':metrics,'query_mean_brier':{k:float(np.mean(v)) for k,v in brier.items()},'incremental_brier':improvement,
            'prediction_gate':bool(prediction_gate),'rotation':rot,'rotation_gate':bool(rotation_gate),
            'rotation_qualified':{k:sum(v) for k,v in rotation_raw.items()},'rotation_contrast_counts':{str(k):rotation.count(k) for k in (-1,0,1)},
            'max_replay_errors':max_errors,'outcomes_sha256':sha(op),'smoke_exact_repeat':True}
        print(json.dumps({'audited':dataset,**analysis['datasets'][dataset]}),flush=True)
    analysis['prediction_result']='PASS' if all(r['prediction_gate'] for r in analysis['datasets'].values()) else 'FAIL'
    analysis['rotation_result']='PASS' if all(r['rotation_gate'] for r in analysis['datasets'].values()) else 'FAIL'
    for name,record in [('tgat_history_coherence_analysis.json',analysis),('tgat_history_coherence_audit.json',{'status':'PASS','native_features_reextracted':native_features,'native_rotations_replayed':sum(r['rotation']['query_count'] for r in analysis['datasets'].values()),'script_sha256':sha(Path(__file__)),'audit_source':str(Path(__file__).relative_to(ROOT)),'repair_note':'runs/tgat_history_coherence/AUDIT_REPLAY_REPAIR.md'})]:
        p=RESULTS/name;assert not p.exists();p.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(analysis,indent=2));print('Independent coherence audit PASS')


if __name__=='__main__':main()
