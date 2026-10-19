"""Mechanism-derived, calibrated signed pair explanations for frozen TGAT."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tarfile
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from sampling_cliff import exact_cancellation as exact
from sampling_cliff.data import target_from_id
from sampling_cliff.gate_clock import GateClockFinder,capture_gate
from sampling_cliff.history_prediction import _load
from sampling_cliff.model import sha256_file
from sampling_cliff.path_direction import local_changes,padding

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RUN=Path(__file__).resolve().parent
PROTOCOL=BASE/'PREREG_TGAT_SIGNED_PAIR_EXPLAINER.md'
LOCK=RUN/'lock.json'
EXTERNAL=Path('/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/QIEA-TGX')
DATASETS=('wikipedia','reddit')
M=6


def save(path,value):
    if path.exists():raise RuntimeError(f'Refusing overwrite {path}')
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def target_file(ds):
    return EXTERNAL/f'dataset/test_data/test_existed_fac_tgat_{ds}.csv'


def pseudo(target):
    return SimpleNamespace(target=target,retimed_event_id=0,crossing_outside_time=target.timestamp)


def six_candidates(finder,target,k):
    _,root,_=finder.get_temporal_neighbor([target.source,target.destination],[target.timestamp]*2,k)
    sides=[]
    for row in root:sides.append(sorted({int(x) for x in row if x},reverse=True))
    pool=[]
    for side in sides:
        for event in side[:3]:
            if event not in pool:pool.append(event)
    for event in sorted(set(sides[0])|set(sides[1]),reverse=True):
        if len(pool)==M:break
        if event not in pool:pool.append(event)
    if len(pool)<M:return None
    return sorted(pool),root.astype(int).tolist()


def plan_for(ds):
    _,data,frozen=_load(ds);table=pd.read_csv(target_file(ds),header=None)
    assert len(table)==100 and table.shape[1]==4
    proposed=[]
    for u,i,ts,event_id in table.itertuples(index=False,name=None):
        event_id=int(event_id);target=target_from_id(data.events,event_id)
        if (target.source,target.destination)!=(int(u),int(i)) or abs(target.timestamp-float(ts))>1e-3:
            raise RuntimeError('External target differs from processed event')
        priority=hashlib.sha256(f'signed-pair-20261017:{ds}:{event_id}'.encode()).hexdigest()
        proposed.append((priority,target))
    proposed.sort(key=lambda x:x[0]);selected=[];rejected=[];seen=set()
    for priority,target in proposed:
        if target.event_id in seen:raise RuntimeError('Repeated external target')
        seen.add(target.event_id)
        chosen=six_candidates(frozen.neighbor_finder,target,frozen.num_neighbors)
        if chosen is None:rejected.append(target.event_id);continue
        events,windows=chosen
        selected.append({'target':asdict(target),'priority':priority,'candidates':events,'windows':windows})
        if len(selected)==40:break
    if len(selected)!=40:raise RuntimeError('Fewer than40 eligible targets')
    return {'dataset':ds,'source_target_count':len(table),'rejected_before_quota':rejected,'cases':selected}


def provenance():
    files=[PROTOCOL,*[RUN/x for x in ('experiment.py','analyze.py','audit.py','test_checks.py','command.sh','idea_card.md','variant_spec.json')],
           *sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'vendor').rglob('*.py')),
           *[target_file(ds) for ds in DATASETS]]
    for ds in DATASETS:
        config,_data,_frozen=_load(ds)
        files += [ROOT/f'configs/{ds}_full_panel.yaml',*[ROOT/config['paths'][x] for x in ('events','node_features','edge_features','checkpoint')]]
    return {str(p):sha256_file(p) for p in dict.fromkeys(files)}


def prepare():
    plans={ds:plan_for(ds) for ds in DATASETS}
    for ds,record in plans.items():save(RUN/f'{ds}_plan.json',record)
    result={'created_at':datetime.now(timezone.utc).isoformat(),
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'provenance':provenance(),
            'plans':{ds:sha256_file(RUN/f'{ds}_plan.json') for ds in DATASETS}}
    save(LOCK,result)
    with tarfile.open(RUN/'locked_sources.tar.gz','w:gz') as arc:
        for path in result['provenance']:
            p=Path(path)
            if p.suffix in ('.py','.sh','.md','.yaml'):
                arc.add(p,arcname=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else f'external/{p.name}')
    print(json.dumps({'target_counts':{ds:len(plans[ds]['cases']) for ds in DATASETS},
                      'rejected':{ds:len(plans[ds]['rejected_before_quota']) for ds in DATASETS}},indent=2))


def read_plan(ds):
    locked=json.loads(LOCK.read_text())
    for path,digest in locked['provenance'].items():
        if sha256_file(path)!=digest:raise RuntimeError(f'Locked source/asset changed: {path}')
    p=RUN/f'{ds}_plan.json'
    if sha256_file(p)!=locked['plans'][ds]:raise RuntimeError('Plan changed')
    return json.loads(p.read_text())


def native_logit(frozen,case,deleted):
    target=target_from_dict(case['target']);probe=pseudo(target)
    finder=GateClockFinder(frozen.neighbor_finder,probe,case['windows'],target.timestamp)
    finder.masked_event_ids.update(int(x) for x in deleted)
    old=frozen.model.ngh_finder
    try:
        frozen.model.ngh_finder=finder
        with torch.no_grad():
            value=frozen.model.get_prob(np.array([target.source]),np.array([target.destination]),
                                        np.array([target.timestamp]),logit=True)
    finally:frozen.model.ngh_finder=old
    return float(value[0])


def target_from_dict(row):
    from sampling_cliff.schemas import TargetEvent
    return TargetEvent(**row)


def surrogate_inputs(frozen,baseline,changes,deleted):
    # Reconstruct all first-layer deletion vectors in the common top space.
    states=exact.route_inputs(frozen,baseline)
    for event in deleted:
        delta=changes[event]
        for side in (0,1):
            states[side]['src']-=delta[side*2].to(frozen.device)
            for name in ('key','value'):
                states[side][name]-=delta[side*2+1].unsqueeze(0).to(frozen.device)
    if deleted:
        null_h,null_e,null_t=padding(frozen,baseline['target_time'])
        for side in (0,1):
            slots=np.flatnonzero(np.isin(baseline['root_ids'][side],deleted))
            if len(slots):
                for name,value in (('key',null_h),('value',null_h),('edge',null_e),('lag',null_t)):
                    states[side][name][:,slots]=value
                states[side]['mask'][:,slots]=True
    return states


def choose(predictions,baseline):
    y=1 if baseline>=0 else -1
    factual=min(predictions,key=lambda pair:(abs(predictions[pair]-baseline),pair))
    counterfactual=min(predictions,key=lambda pair:(-y*(baseline-predictions[pair]),pair))
    return {'factual':list(factual),'counterfactual':list(counterfactual)}


def explain(ds):
    plan=read_plan(ds);_,_,frozen=_load(ds)
    result={'dataset':ds,'lock_sha256':sha256_file(LOCK),'started_at':datetime.now(timezone.utc).isoformat(),'cases':[]}
    for index,case in enumerate(plan['cases']):
        target=target_from_dict(case['target']);probe=pseudo(target);start=time.monotonic()
        baseline=capture_gate(frozen,probe,case['windows'],target.timestamp)
        f0=baseline['logit'];ids=case['candidates'];pairs=list(itertools.combinations(ids,2))
        feature_start=time.monotonic();changes=local_changes(frozen,baseline,ids)
        g0=exact.score_inputs(frozen,surrogate_inputs(frozen,baseline,changes,()))
        if abs(g0-f0)>1e-6:raise RuntimeError('Unmasked surrogate identity failed')
        surrogate={}
        for event in ids:surrogate[str(event)]=exact.score_inputs(frozen,surrogate_inputs(frozen,baseline,changes,(event,)))
        singleton={str(event):native_logit(frozen,case,(event,)) for event in ids}
        errors={str(event):abs(surrogate[str(event)]-singleton[str(event)]) for event in ids}
        if max(errors.values())>1e-5:raise RuntimeError(f'Singleton surrogate/native mismatch: {max(errors.values())}')
        additive={};calibrated={};interaction={}
        for pair in pairs:
            key=','.join(map(str,pair));i,j=map(str,pair)
            approx=exact.score_inputs(frozen,surrogate_inputs(frozen,baseline,changes,pair))
            tau=approx-surrogate[i]-surrogate[j]+g0
            additive[pair]=singleton[i]+singleton[j]-f0
            calibrated[pair]=additive[pair]+tau
            interaction[key]=tau
        selected={'additive':choose(additive,f0),'csi':choose(calibrated,f0),
                  'recency':{'factual':sorted(ids[-2:]),'counterfactual':sorted(ids[-2:])}}
        result['cases'].append({'target_event_id':target.event_id,'baseline_logit':f0,'candidates':ids,
                                'singleton_logits':singleton,'singleton_surrogate':surrogate,
                                'singleton_identity_errors':errors,'interaction_tau':interaction,
                                'additive_predictions':{','.join(map(str,k)):v for k,v in additive.items()},
                                'csi_predictions':{','.join(map(str,k)):v for k,v in calibrated.items()},
                                'selected':selected,'feature_and_selection_seconds':time.monotonic()-feature_start,
                                'total_explain_seconds':time.monotonic()-start,
                                'native_calls':6,'top_surrogate_calls':22,'lower_local_masks':6})
        if (index+1)%10==0:print(json.dumps({'dataset':ds,'explained':index+1}),flush=True)
    result['finished_at']=datetime.now(timezone.utc).isoformat()
    save(RUN/f'{ds}_selections.json',result)


def seal_selections():
    for ds in DATASETS:read_plan(ds)
    files={ds:sha256_file(RUN/f'{ds}_selections.json') for ds in DATASETS}
    save(RUN/'selections_manifest.json',{'created_at':datetime.now(timezone.utc).isoformat(),
                                          'lock_sha256':sha256_file(LOCK),'selections':files})


def evaluate(ds):
    plan=read_plan(ds);manifest=json.loads((RUN/'selections_manifest.json').read_text())
    if manifest['lock_sha256']!=sha256_file(LOCK):raise RuntimeError('Selection manifest lock differs')
    for name,digest in manifest['selections'].items():
        if sha256_file(RUN/f'{name}_selections.json')!=digest:raise RuntimeError('Selection changed before outcome')
    chosen=json.loads((RUN/f'{ds}_selections.json').read_text());_,_,frozen=_load(ds)
    result={'dataset':ds,'manifest_sha256':sha256_file(RUN/'selections_manifest.json'),
            'started_at':datetime.now(timezone.utc).isoformat(),'cases':[]}
    for index,(case,prior) in enumerate(zip(plan['cases'],chosen['cases'])):
        assert case['target']['event_id']==prior['target_event_id']
        pairs=list(itertools.combinations(case['candidates'],2));native={}
        started=time.monotonic()
        for pair in pairs:native[','.join(map(str,pair))]=native_logit(frozen,case,pair)
        result['cases'].append({'target_event_id':prior['target_event_id'],'native_pair_logits':native})
        result['cases'][-1]['native_pair_evaluation_seconds']=time.monotonic()-started
        if (index+1)%10==0:print(json.dumps({'dataset':ds,'evaluated':index+1}),flush=True)
    result['finished_at']=datetime.now(timezone.utc).isoformat();save(RUN/f'{ds}_outcomes.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','explain','seal','evaluate'))
    parser.add_argument('--dataset',choices=DATASETS);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    elif args.stage=='seal':seal_selections()
    elif args.stage=='explain':explain(args.dataset)
    else:evaluate(args.dataset)
