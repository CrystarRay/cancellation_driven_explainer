"""One fixed local-history coherence predictor and separate nonlinear rotation test."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import gzip
import json
from pathlib import Path
import tarfile
import time

import numpy as np
import torch

from sampling_cliff import exact_cancellation as exact
from sampling_cliff import balance_intervention as intervention
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.history_prediction import _load,_probe
from sampling_cliff.model import sha256_file
from sampling_cliff.path_direction import local_changes
from sampling_cliff.data import load_config
from sampling_cliff.tgat_why import _save

ROOT,BASE,RESULTS=exact.ROOT,exact.BASE,exact.RESULTS
RUN=Path(__file__).resolve().parent
PROTOCOL=BASE/'PREREG_TGAT_HISTORY_COHERENCE.md'
MODEL=RESULTS/'tgat_history_coherence_models.json'
LOCK=RESULTS/'tgat_history_coherence_lock.json'
NAMES=['log_path_count','log_pair_frequency','log_focal_change_budget','log_complement_change_budget','endpoint_count_balance']


def geometry(d0,d1):
    a,b=np.asarray(d0,dtype=float),np.asarray(d1,dtype=float)
    na,nb=float(np.linalg.norm(a)),float(np.linalg.norm(b));den=na*na+nb*nb
    return {'score':2*max(float(a@b),0.)/den if den else 0.,
            'potential':2*na*nb/den if den else 0.,'norms':[na,nb],
            'rotation_priority':2*na*nb*(na+nb)/den if den else 0.}


def features(frozen,plan):
    probe=_probe(plan['probe']);windows=plan['windows'][0]
    old=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
    deltas=local_changes(frozen,old,plan['panel'])
    rows={}
    for event in plan['panel']:
        prior=plan['events'][str(event)]
        paths=exact.physical_paths(old,event,deltas[event])
        sums=np.zeros((2,old['top'][0]['src'].shape[-1]),dtype=float);counts=[0,0]
        for p in paths:
            side=p['group']//2;sums[side]+=deltas[event][p['group']][p['row']].double().numpy();counts[side]+=1
        row={**geometry(*sums),'endpoint_sums':sums.tolist(),'counts':counts,'eligible':prior['eligible'],
             'focal_name':prior['focal_name'],'controls':prior['control_features']+[2*min(counts)/sum(counts) if sum(counts) else 0.]}
        rows[str(event)]=row
    candidates=[e for e in plan['panel'] if rows[str(e)]['eligible'] and min(rows[str(e)]['norms'])>1e-12]
    chosen=min(candidates,key=lambda e:(-rows[str(e)]['rotation_priority'],e)) if candidates else None
    return {'probe':plan['probe'],'windows':windows,'panel':plan['panel'],'events':rows,'rotation_event':chosen}


def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-35,35)))


def fit_model(cases,with_coherence):
    x=[];y=[];weights=[]
    for rows in cases:
        for r in rows:
            x.append(r['controls']+([r['score']] if with_coherence else []));y.append(r['label']);weights.append(1/len(rows))
    x,y,weights=np.asarray(x),np.asarray(y),np.asarray(weights)
    weights/=weights.sum();mean=np.sum(x*weights[:,None],axis=0)
    scale=np.sqrt(np.sum((x-mean)**2*weights[:,None],axis=0));scale[scale<1e-12]=1
    design=np.column_stack([np.ones(len(x)),(x-mean)/scale]);beta=np.zeros(design.shape[1])
    for _ in range(2000):
        update=design.T@(weights*(sigmoid(design@beta)-y));update[1:]+=.01*beta[1:];beta-=.1*update
    return {'features':NAMES+(['history_change_coherence'] if with_coherence else []),'mean':mean.tolist(),
            'scale':scale.tolist(),'intercept':float(beta[0]),'coefficients':beta[1:].tolist()}


def predict(model,row):
    x=np.array(row['controls']+([row['score']] if len(model['features'])==6 else []))
    return float(sigmoid(model['intercept']+((x-model['mean'])/model['scale'])@model['coefficients']))


def fit():
    if MODEL.exists():raise RuntimeError('Never overwrite coherence model')
    cases=[];inputs=[];thresholds={}
    for dataset in ('wikipedia','reddit'):
        p=RESULTS/f'{dataset}_cancellation_condition_features.json';y=RESULTS/f'{dataset}_cancellation_condition_outcomes.json'
        planned=json.loads(p.read_text())['cases'];out=json.loads(y.read_text())['cases']
        _,_,frozen=_load(dataset);allfeatures=[];scores=[]
        for plan,actual in zip(planned,out):
            f=features(frozen,plan);allfeatures.append(f);rows=[]
            assert f['probe']['target']['event_id']==actual['target_event_id']
            for event in f['panel']:
                r=f['events'][str(event)]
                if r['eligible']:
                    rows.append({**r,'label':actual['contexts']['old'][str(event)]['physical']['qualified']});scores.append(r['score'])
            cases.append(rows)
        fp=RESULTS/f'{dataset}_history_coherence_development_features.json'
        if fp.exists():raise RuntimeError('Never overwrite development features')
        _save(fp,{'dataset':dataset,'cases':allfeatures});inputs += [p,y,fp]
        thresholds[dataset]=float(np.median(scores))
    models={'baseline':fit_model(cases,False),'with_coherence':fit_model(cases,True)}
    _save(MODEL,{'created_at':datetime.now(timezone.utc).isoformat(),'models':models,'thresholds':thresholds,
        'protocol_sha256':sha256_file(PROTOCOL),'script_sha256':sha256_file(__file__),
        'development_inputs_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in inputs}})
    print(json.dumps({'coherence_coefficient':models['with_coherence']['coefficients'][-1],'thresholds':thresholds},indent=2))


def read_models():
    model=json.loads(MODEL.read_text())
    if model['protocol_sha256']!=sha256_file(PROTOCOL) or model['script_sha256']!=sha256_file(__file__):raise RuntimeError('Fitted coherence source/protocol changed')
    for relative,digest in model['development_inputs_sha256'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Development input changed:{relative}')
    return model


def source_hashes(dataset,inputs):
    config=load_config(ROOT/f'configs/{dataset}_full_panel.yaml')
    files=[*sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'vendor').rglob('*.py')),
           RUN/'experiment.py',RUN/'audit.py',RUN/'test_checks.py',RUN/'idea_card.md',RUN/'variant_spec.json',RUN/'command.sh',PROTOCOL,MODEL,
           ROOT/f'configs/{dataset}_full_panel.yaml',*inputs]
    files += [ROOT/config['paths'][k] for k in ('events','node_features','edge_features','checkpoint')]
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in files}


def prepare(dataset):
    model=read_models();ledger=RESULTS/f'{dataset}_balance_support_screened.jsonl.gz'
    parent=RESULTS/f'{dataset}_balance_support_plans.json';support=json.loads(parent.read_text())
    if sha256_file(ledger)!=support['ledger_sha256']:raise RuntimeError('Screening ledger changed')
    output=RESULTS/f'{dataset}_history_coherence_features.json'
    if output.exists():raise RuntimeError('Never overwrite coherence features')
    selected=[]
    for line in gzip.open(ledger,'rt',encoding='utf-8'):
        record=json.loads(line);plan=record['base_plan'];c=record['intervention_plan']
        if plan is not None and c['selected'] is None and any(r['eligible'] for r in plan['events'].values()):
            selected.append((record['screen_index'],plan))
            if len(selected)==100:break
    if len(selected)!=100:raise RuntimeError('Fewer than100 eligible outcome-unseen unmatched queries')
    enrolled={c['probe']['target']['event_id'] for c in support['cases']}
    if any(p['probe']['target']['event_id'] in enrolled for _,p in selected):raise RuntimeError('Cohort overlap')
    _,_,frozen=_load(dataset);result={'dataset':dataset,'cases':[],'ledger_indices':[],'model_sha256':sha256_file(MODEL)}
    for index,plan in selected:
        f=features(frozen,plan)
        for row in f['events'].values():
            row['predictions']={name:predict(m,row) for name,m in model['models'].items()}
            row['group']='low' if row['score']<=model['thresholds'][dataset] else 'high'
        result['cases'].append(f);result['ledger_indices'].append(index)
    result['provenance']=source_hashes(dataset,[ledger,parent]);_save(output,result)
    with tarfile.open(str(output)+'.sources.tar.gz','w:gz') as archive:
        for relative in result['provenance']:
            p=ROOT/relative
            if p.suffix not in ('.csv','.npy','.pth','.gz'):archive.add(p,arcname=relative)


def read_features(dataset):
    source=json.loads((RESULTS/f'{dataset}_history_coherence_features.json').read_text())
    for relative,digest in source['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Coherence source/input changed:{relative}')
    return source


def lock():
    if LOCK.exists():raise RuntimeError('Never overwrite coherence prediction lock')
    read_models();result={'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256_file(PROTOCOL),'model_sha256':sha256_file(MODEL),'datasets':{}}
    for dataset in ('wikipedia','reddit'):
        source=read_features(dataset)
        assert len(source['cases'])==100
        result['datasets'][dataset]={'features_sha256':sha256_file(RESULTS/f'{dataset}_history_coherence_features.json'),'queries':100}
    _save(LOCK,result);print(json.dumps(result,indent=2))


def rotated(changes,paths,side,target):
    result=[x.clone() for x in changes];selected=[p for p in paths if p['group']//2==side]
    matrix=np.array([changes[p['group']][p['row']].double().numpy() for p in selected])
    original_sum=matrix.sum(0);norm=np.linalg.norm(original_sum);unit=original_sum/norm
    target=np.asarray(target,dtype=float);v=unit-target;vv=float(v@v)
    moved=matrix-2*np.outer(matrix@v,v)/vv if vv>1e-24 else matrix.copy()
    gram=matrix@matrix.T;error=float(np.max(abs(gram-moved@moved.T))/max(1.,float(np.max(abs(gram)))))
    if error>1e-10:raise RuntimeError('Householder changed intra-endpoint Gram matrix')
    cast=moved.astype(np.float32);before=np.linalg.norm(matrix,axis=1)
    cast_error=float(np.max(abs(np.linalg.norm(cast.astype(float),axis=1)-before)/np.maximum(before,1e-12)))
    if cast_error>1e-5:raise RuntimeError('Injected norm drift')
    for p,x in zip(selected,cast):result[p['group']][p['row']]=torch.from_numpy(x)
    return result,{'gram_relative_error':error,'cast_norm_relative_error':cast_error,
                   'original_endpoint_sum':original_sum.tolist(),'rotated_endpoint_sum':moved.sum(0).tolist()}


def rotation_effects(frozen,case,event):
    probe=_probe(case['probe']);windows=case['windows'];f=case['events'][str(event)];focal=f['focal_name']
    old=capture_gate(frozen,probe,windows,probe.crossing_outside_time);delta=local_changes(frozen,old,[event])[event]
    paths=exact.physical_paths(old,event,delta);focal_side=int(focal.split('/')[0]);other=1-focal_side
    sums=np.array(f['endpoint_sums']);target=sums[focal_side]/np.linalg.norm(sums[focal_side])
    result={'event':event,'focal_name':focal,'rotated_endpoint':other,'contexts':{}}
    d0=old['logit']-exact.route_score(frozen,old,event)
    focal_effects=[]
    for name,sign in (('high',1),('low',-1)):
        changed,errors=rotated(delta,paths,other,sign*target)
        errors['unmasked_identity']=abs(exact.route_score(frozen,old,deltas=changed)-old['logit'])
        if errors['unmasked_identity']>1e-6:raise RuntimeError('Rotation changed unmasked baseline')
        p=exact.packet_partition(changed,paths,focal);c=exact.packet_partition(changed,paths,focal,True)
        dp=old['logit']-exact.route_score(frozen,old,event,p);dc=old['logit']-exact.route_score(frozen,old,event,c)
        da=old['logit']-exact.route_score(frozen,old,event,changed)
        raw=exact.cancellation_record(d0,dp,dc,da,True);native_error=0.
        for partial,effect in ((p,dp),(c,dc),(changed,da)):
            inputs=exact.route_inputs(frozen,old,event,partial)
            native=exact.native_clamped_score(frozen,probe,windows,probe.crossing_outside_time,old,event,inputs)
            native_error=max(native_error,abs(old['logit']-native-effect))
        if native_error>1e-5:raise RuntimeError('Native rotation clamp mismatch')
        sums2=np.zeros_like(sums)
        for path in paths:sums2[path['group']//2]+=changed[path['group']][path['row']].double().numpy()
        result['contexts'][name]={'physical':raw,'errors':{**errors,'native_clamps':native_error},'realized_geometry':geometry(*sums2)}
        focal_effects.append(dp)
    if abs(focal_effects[0]-focal_effects[1])>1e-6:raise RuntimeError('Focal deletion effect changed')
    result['focal_effect_invariance_error']=abs(focal_effects[0]-focal_effects[1])
    return result


def evaluate(dataset,smoke=False):
    locked=json.loads(LOCK.read_text());source=read_features(dataset)
    if sha256_file(RESULTS/f'{dataset}_history_coherence_features.json')!=locked['datasets'][dataset]['features_sha256'] or sha256_file(PROTOCOL)!=locked['protocol_sha256']:raise RuntimeError('Locked coherence features changed')
    output=RESULTS/f'{dataset}_history_coherence_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():raise RuntimeError('Never overwrite coherence outcomes')
    _,_,frozen=_load(dataset);result={'dataset':dataset,'lock_sha256':sha256_file(LOCK),'started_at':datetime.now(timezone.utc).isoformat(),'cases':[]}
    started=time.monotonic()
    for index,case in enumerate(source['cases'][:2] if smoke else source['cases']):
        probe=_probe(case['probe']);rows={}
        for event in case['panel']:
            row=case['events'][str(event)]
            if row['eligible']:rows[str(event)]=intervention.measure(frozen,probe,case['windows'],event,row['focal_name'])
        rotation=rotation_effects(frozen,case,case['rotation_event']) if case['rotation_event'] is not None else None
        result['cases'].append({'target_event_id':probe.target.event_id,'events':rows,'rotation':rotation})
        if (index+1)%10==0:print(json.dumps({'stage':'coherence_outcomes','dataset':dataset,'completed':index+1,'seconds':time.monotonic()-started}),flush=True)
    result['elapsed_seconds']=time.monotonic()-started;_save(output,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('fit','prepare','lock','evaluate'))
    p.add_argument('--dataset',choices=('wikipedia','reddit'));p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.stage=='fit':fit()
    elif a.stage=='prepare':prepare(a.dataset)
    elif a.stage=='lock':lock()
    else:evaluate(a.dataset,a.smoke)


if __name__=='__main__':main()
