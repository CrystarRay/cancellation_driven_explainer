"""Prospective common-support recruitment with unchanged balance intervention rules."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import json
import subprocess
import tarfile
import time

import numpy as np

from . import balance_intervention as intervention
from . import cancellation_balance as balance
from . import exact_cancellation as exact
from .data import load_config
from .gate_clock import plan_gate_case
from .history_prediction import _load, _probe
from .model import sha256_file
from .selection import select_boundary_probes
from .tgat_why import _save

ROOT,BASE,RESULTS=exact.ROOT,exact.BASE,exact.RESULTS
RUN=BASE/'runs/tgat_balance_support'
PROTOCOL=BASE/'PREREG_TGAT_BALANCE_SUPPORT.md'
LOCK=RESULTS/'tgat_balance_support_lock.json'
TARGET,MINIMUM,CAP=60,30,1500


def previous_inventory(dataset):
    paths=set(BASE.glob(f'*{dataset}*selection.json'))|set(RESULTS.glob(f'{dataset}_*.json'))
    paths|=set(RESULTS.glob(f'*{dataset}*selection.json'))
    return sorted(p for p in paths if '_balance_support_' not in p.name and not p.name.endswith('.progress.json'))


def source_hashes(dataset,extra):
    config=load_config(ROOT/f'configs/{dataset}_full_panel.yaml')
    files=[*sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'tests').glob('*.py')),
           *sorted((ROOT/'vendor').rglob('*.py')),PROTOCOL,RUN/'idea_card.md',RUN/'variant_spec.json',
           RUN/'command.sh',RUN/'audit.py',BASE/'PREREG_TGAT_BALANCE_INTERVENTION.md',
           BASE/'runs/tgat_balance_intervention/audit.py',ROOT/f'configs/{dataset}_full_panel.yaml',
           BASE/'runs/tgat_balance_intervention/run_summary.json',BASE/'runs/tgat_cancellation_balance/run_summary.json',*extra]
    files += [ROOT/config['paths'][k] for k in ('events','node_features','edge_features','checkpoint')]
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in files}


def screen_one(frozen,events,probe):
    try:
        sampler=plan_gate_case(frozen,probe)
    except RuntimeError as error:
        if str(error)!='Empty all-cell retained panel; do not silently drop case':raise
        return {'probe':probe.to_dict(),'base_plan':None,'intervention_plan':None,'rejection':'empty_retained_panel'}
    base=exact.plan_case(frozen,events,probe,sampler['windows'],sampler['panel'])
    prepared=intervention.prepare_case(frozen,base)
    return {'probe':probe.to_dict(),'base_plan':base,'intervention_plan':prepared,
            'rejection':None if prepared['selected'] is not None else 'no_fixed_rule_matched_pair'}


def prepare(dataset):
    output=RESULTS/f'{dataset}_balance_support_plans.json'
    queue_path=RESULTS/f'{dataset}_balance_support_queue.json'
    ledger=RESULTS/f'{dataset}_balance_support_screened.jsonl.gz'
    selection=RESULTS/f'{dataset}_balance_support_selection.json'
    if any(p.exists() for p in (output,queue_path,ledger,selection)):
        raise RuntimeError('Never overwrite recruitment artifacts')
    paths=previous_inventory(dataset)
    contexts,targets=balance.prior_ids(paths)
    config,data,frozen=_load(dataset)
    probes,manifest=select_boundary_probes(data.events,frozen.neighbor_finder,dataset=dataset,
        seed=int(config['seed']),test_start_ratio=.85,target_count=len(data.events),k=10)
    unused=[p for p in probes if p.context_node not in contexts and p.target.event_id not in targets]
    queue=unused[:CAP]
    _save(queue_path,{'dataset':dataset,'created_at':datetime.now(timezone.utc).isoformat(),
        'available_unused_contexts':len(unused),'queue':[p.to_dict() for p in queue],
        'selection_manifest':manifest,'excluded_contexts':sorted(contexts),'excluded_targets':sorted(targets),
        'prior_inventory_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in paths}})
    result={'dataset':dataset,'cases':[],'started_at':datetime.now(timezone.utc).isoformat(),
            'screened_count':0,'structural_coverage':0,'empty_panels':0}
    screened=[];started=time.monotonic()
    with gzip.open(ledger,'wt',encoding='utf-8') as stream:
        for index,probe in enumerate(queue):
            record=screen_one(frozen,data.events,probe)
            record['screen_index']=index
            stream.write(json.dumps(record,sort_keys=True,separators=(',',':'))+'\n')
            screened.append(probe.to_dict())
            result['screened_count']+=1
            p=record['intervention_plan']
            if p is None:result['empty_panels']+=1
            elif p['selected'] is not None:result['cases'].append(p)
            if p is not None and any(e['structural_treatments'] and e['structural_controls'] for e in p['events'].values()):
                result['structural_coverage']+=1
            if (index+1)%25==0 or len(result['cases'])==TARGET:
                stream.flush()
                print(json.dumps({'stage':'support_recruitment','dataset':dataset,'screened':index+1,
                    'recruited':len(result['cases']),'available':len(unused),'seconds':time.monotonic()-started}),flush=True)
                _save(str(output)+'.progress.json',{**result,'cases':[{'probe':c['probe'],'selected':c['selected']} for c in result['cases']]})
            if len(result['cases'])==TARGET:break
    _save(selection,{'dataset':dataset,'probes':screened,'enrolled_targets':[c['probe']['target']['event_id'] for c in result['cases']],
        'excluded_contexts':sorted(contexts),'excluded_targets':sorted(targets),
        'queue_sha256':sha256_file(queue_path),'ledger_sha256':sha256_file(ledger)})
    result.update({'available_unused_contexts':len(unused),'queue_sha256':sha256_file(queue_path),
                   'ledger_sha256':sha256_file(ledger),'selection_sha256':sha256_file(selection),
                   'elapsed_seconds':time.monotonic()-started,
                   'stop_reason':'target60' if len(result['cases'])==TARGET else 'queue_or_cap_exhausted'})
    result['provenance']=source_hashes(dataset,[queue_path,selection])
    _save(output,result)
    with tarfile.open(str(output)+'.sources.tar.gz','w:gz') as archive:
        for relative in result['provenance']:
            p=ROOT/relative
            if p.suffix not in ('.csv','.npy','.pth'):archive.add(p,arcname=relative)


def read_plan(dataset):
    source=json.loads((RESULTS/f'{dataset}_balance_support_plans.json').read_text())
    for relative,digest in source['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Support source/input changed:{relative}')
    for suffix,field in (('queue.json','queue_sha256'),('selection.json','selection_sha256'),('screened.jsonl.gz','ledger_sha256')):
        if sha256_file(RESULTS/f'{dataset}_balance_support_{suffix}')!=source[field]:raise RuntimeError(f'Support {suffix} changed')
    return source


def lock():
    if LOCK.exists():raise RuntimeError('Never overwrite support decision/prediction lock')
    result={'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256_file(PROTOCOL),
            'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),'datasets':{}}
    for dataset in ('wikipedia','reddit'):
        source=read_plan(dataset)
        result['datasets'][dataset]={'enrolled':len(source['cases']),'screened':source['screened_count'],
            'plans_sha256':sha256_file(RESULTS/f'{dataset}_balance_support_plans.json'),
            'minimum_gate':len(source['cases'])>=MINIMUM}
    result['proceed_to_outcomes']=all(s['minimum_gate'] for s in result['datasets'].values())
    _save(LOCK,result)
    print(json.dumps(result,indent=2))


def cancellation(terms,paths):
    effects=[float(sum(t for t,p in zip(terms,paths) if p['group']//2==s)) for s in (0,1)]
    budget=sum(map(abs,effects))
    return {'endpoint_effects':effects,'normalized_cancellation':(budget-abs(sum(effects)))/budget if budget else 0.,
            'opposed_meaningful':effects[0]*effects[1]<0 and min(map(abs,effects))>=.01}


def common_readout(contexts,focal):
    old=contexts['old']['affine']
    index=next((j for j,p in enumerate(old['paths']) if p['name']==focal),None)
    if index is None:return {'defined':False}
    donor=np.asarray(old['weights'][index],dtype=float)
    norm=float(np.linalg.norm(donor))
    if norm<=1e-12:return {'defined':False}
    unit=donor/norm
    result={'defined':True,'donor_name':focal,'old_donor_norm':norm,'donor_unit':unit.tolist(),'contexts':{}}
    for name,context in contexts.items():
        affine=context['affine'];w=np.asarray(affine['weights']);d=np.asarray(affine['deltas'])
        norms=np.linalg.norm(w,axis=1)
        changed=norms[:,None]*unit
        terms=np.sum(changed*d,axis=1)
        error=float(np.max(abs(np.linalg.norm(changed,axis=1)-norms)/np.maximum(norms,1e-12)))
        if error>1e-10:raise RuntimeError('Common-readout norm change')
        result['contexts'][name]={**cancellation(terms,affine['paths']),'coefficient_norm_error':error}
    return result


def evaluate(dataset,smoke=False):
    locked=json.loads(LOCK.read_text())
    if not locked['proceed_to_outcomes']:raise RuntimeError('Support sample insufficient; no new outcome work')
    source=read_plan(dataset)
    if sha256_file(PROTOCOL)!=locked['protocol_sha256'] or sha256_file(RESULTS/f'{dataset}_balance_support_plans.json')!=locked['datasets'][dataset]['plans_sha256']:
        raise RuntimeError('Support source changed after lock')
    output=RESULTS/f'{dataset}_balance_support_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():raise RuntimeError('Never overwrite support outcomes')
    _,_,frozen=_load(dataset)
    result={'dataset':dataset,'lock_sha256':sha256_file(LOCK),'started_at':datetime.now(timezone.utc).isoformat(),'cases':[]}
    started=time.monotonic()
    for index,case in enumerate(source['cases'][:2] if smoke else source['cases']):
        selected=case['selected'];probe=_probe(case['probe']);event=selected['event']
        contexts={name:intervention.measure(frozen,probe,windows,event,selected['focal_name']) for name,windows in
            [('old',case['windows']),('treatment',selected['treatment']['windows']),('control',selected['control']['windows'])]}
        direction=int(np.sign(selected['treatment']['score']-case['events'][str(event)]['baseline']['score']))
        result['cases'].append({'target_event_id':probe.target.event_id,'event':event,'direction':direction,
            'contexts':contexts,'common_readout':common_readout(contexts,selected['focal_name'])})
        if (index+1)%10==0:
            print(json.dumps({'stage':'support_outcomes','dataset':dataset,'completed':index+1,'seconds':time.monotonic()-started}),flush=True)
    result['elapsed_seconds']=time.monotonic()-started
    _save(output,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','lock','evaluate'))
    p.add_argument('--dataset',choices=('wikipedia','reddit'));p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.dataset)
    elif a.stage=='lock':lock()
    else:evaluate(a.dataset,a.smoke)


if __name__=='__main__':main()
