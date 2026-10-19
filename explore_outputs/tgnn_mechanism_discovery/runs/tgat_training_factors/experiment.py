"""Frozen conditional factor analysis and full nonlinear interface swaps."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.util
import itertools
import json
import math
from pathlib import Path
import subprocess
import tarfile
from types import SimpleNamespace

import numpy as np
import torch

from sampling_cliff import exact_cancellation as exact
from sampling_cliff import cancellation_channels as channels
from sampling_cliff import cancellation_nonlinearity as nonlinear
from sampling_cliff import cancellation_geometry as geometry
from sampling_cliff.gate_clock import capture_gate
from sampling_cliff.history_prediction import _probe
from sampling_cliff.model import build_neighbor_finder, sha256_file
from sampling_cliff.path_direction import local_changes

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RUN=Path(__file__).resolve().parent
OLD=BASE/'runs/tgat_training_origin'
PROTOCOL=BASE/'PREREG_TGAT_TRAINING_FACTORS.md'
LOCK=RUN/'lock.json'
SEEDS=(101,202,303)
STATES=('I','N','S')
spec=importlib.util.spec_from_file_location('origin',OLD/'experiment.py')
origin=importlib.util.module_from_spec(spec);spec.loader.exec_module(origin)


def save(path, value):
    if path.exists():raise RuntimeError(f'Refusing overwrite: {path}')
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def identity(paths):
    return [(p['name'],p['group'],p['row']) for p in paths]


def metrics(terms, focal):
    ep=float(terms[focal]);ec=float(np.sum(terms)-ep);ea=ep+ec
    budget=abs(ep)+abs(ec)
    return {'ep':ep,'ec':ec,'ea':ea,'budget':budget,
            'C':(budget-abs(ea))/budget if budget>1e-12 else 0.,
            'opposed':bool(ep*ec<0),
            'strong':bool(ep*ec<0 and min(abs(ep),abs(ec))>=.01 and max(abs(ep),abs(ec))-abs(ea)>=.01)}


def shapley(values, n):
    result=[]
    for j in range(n):
        contribution=0.
        for mask in range(1<<n):
            if mask&(1<<j):continue
            k=mask.bit_count()
            contribution+=math.factorial(k)*math.factorial(n-k-1)/math.factorial(n)*(values[mask|(1<<j)]-values[mask])
        result.append(float(contribution))
    assert abs(sum(result)-(values[(1<<n)-1]-values[0]))<1e-10
    return result


def factor_case(reference, target, focal_name):
    assert identity(reference['paths'])==identity(target['paths'])
    focal=[p['name'] for p in reference['paths']].index(focal_name)
    w=[np.asarray(a['weights'],dtype=float) for a in (reference,target)]
    d=[np.asarray(a['deltas'],dtype=float) for a in (reference,target)]
    norms=[np.linalg.norm(a,axis=1) for a in w]
    if any(np.any(n<=1e-12) for n in norms):return {'defined':False}
    unit=[a/n[:,None] for a,n in zip(w,norms)]
    cells={}
    for bits in range(8):
        u,n,h=[int(bool(bits&(1<<j))) for j in range(3)]
        changed=norms[n][:,None]*unit[u]
        terms=np.einsum('ij,ij->i',changed,d[h])
        cell=metrics(terms,focal)
        normalized=metrics(terms/np.linalg.norm(changed),focal)
        if abs(cell['C']-normalized['C'])>1e-10:raise RuntimeError('Global-scale control failed')
        cells[str(bits)]={**cell,'terms':terms.tolist(),'unit_matrix_C':normalized['C']}
    return {'defined':True,'cells':cells,
            'shapley':{m:shapley({b:cells[str(b)][m] for b in range(8)},3) for m in ('C','strong')},
            'final_minus_revert':{m:[float(cells['7'][m]-cells[str(7^(1<<j))][m]) for j in range(3)] for m in ('C','strong')}}


def old_rows(diagnostics, seed):
    return {'I':diagnostics['trajectories'][f'{seed}/normal']['0']['cases'],
            'N':diagnostics['trajectories'][f'{seed}/normal']['1024']['cases'],
            'S':diagnostics['trajectories'][f'{seed}/shuffled']['1024']['cases']}


def provenance():
    files=[PROTOCOL,*[RUN/n for n in ('experiment.py','audit.py','test_checks.py','command.sh','idea_card.md','variant_spec.json')],
           OLD/'experiment.py',OLD/'run_summary.json',OLD/'final_checks.json',
           *sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'vendor').rglob('*.py'))]
    # The origin summary uses a versioned final manifest; the summary itself is sufficient if no final_checks.json.
    files=[p for p in files if p.exists()]
    origin_lock=json.loads(origin.LOCK.read_text())
    files.extend(ROOT/p for p in origin_lock['provenance'])
    files.extend([origin.LOCK,BASE/'results/tgat_training_origin_analysis.json',BASE/'results/tgat_training_origin_audit.json'])
    for ds in ('wikipedia','reddit'):
        origin.read_plan(ds)
        files.extend([BASE/f'results/{ds}_training_origin_plan.json',BASE/f'results/{ds}_training_origin_diagnostics.json'])
        for seed in SEEDS:
            for arm,step in (('normal',0),('normal',1024),('shuffled',1024)):
                directory=OLD/f'{ds}_{seed}_{arm}'
                files.extend([directory/f'step{step}.pth',directory/'trajectory.json'])
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in dict.fromkeys(files)}


def prepare():
    result={'created_at':datetime.now(timezone.utc).isoformat(),
            'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'provenance':provenance()}
    save(LOCK,result)
    with tarfile.open(RUN/'locked_sources.tar.gz','w:gz') as archive:
        for relative in result['provenance']:
            p=ROOT/relative
            if p.suffix in ('.py','.sh','.md','.yaml'):archive.add(p,arcname=relative)
    print('New factor/hybrid sources and inputs locked before outputs',flush=True)


def verify_lock():
    locked=json.loads(LOCK.read_text())
    for relative,digest in locked['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Locked input changed: {relative}')
    return locked


def models_for(ds, seed, data, finder, cls):
    result={}
    for state,(arm,step) in zip(STATES,(('normal',0),('normal',1024),('shuffled',1024))):
        path=OLD/f'{ds}_{seed}_{arm}/step{step}.pth'
        model=origin.make_model(cls,finder,data,torch.device('cpu'))
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model']);model.eval()
        for parameter in model.parameters():parameter.requires_grad_(False)
        result[state]=SimpleNamespace(model=model,device=torch.device('cpu'),num_layers=2,num_neighbors=10,neighbor_finder=finder)
    return result


def bundle(frozen, case):
    probe=_probe(case['probe']);event=case['event']
    baseline=capture_gate(frozen,probe,case['windows'],probe.crossing_outside_time)
    delta=local_changes(frozen,baseline,[event])[event]
    paths=exact.physical_paths(baseline,event,delta)
    p=exact.packet_partition(delta,paths,case['focal_name'])
    c=exact.packet_partition(delta,paths,case['focal_name'],True)
    inputs={'baseline':exact.route_inputs(frozen,baseline)}
    for name,partial in (('0',None),('p',p),('c',c),('a',delta)):
        inputs[name]=exact.route_inputs(frozen,baseline,event,partial)
    return {'baseline':baseline,'delta':delta,'paths':paths,'inputs':inputs}


def hybrid(receiver, donor, case):
    inputs=donor['inputs'];baseline=donor['baseline'];probe=_probe(case['probe'])
    reference=channels.project(receiver,inputs['0'])
    logits={};native={}
    for name,values in inputs.items():
        logits[name]=exact.score_inputs(receiver,values)
        native[name]=channels.native_score(receiver,probe,case['windows'],baseline,
                                          None if name=='baseline' else case['event'],values,reference,7)
    error=max(abs(logits[k]-native[k]) for k in logits)
    if error>1e-5:raise RuntimeError(f'Full nonlinear native hybrid mismatch: {error}')
    effects={k:logits['baseline']-logits[k] for k in ('0','p','c','a')}
    record=exact.cancellation_record(effects['0'],effects['p'],effects['c'],effects['a'],True)
    budget=abs(record['ep'])+abs(record['ec'])
    return {'logits':logits,'native_logits':native,'native_max_error':error,'physical':record,
            'C_native':(budget-abs(record['ea']))/budget if budget>1e-12 else 0.,'budget':budget}


def check_diagonal(receiver, donor, case, old, cell):
    error=max(abs(cell['physical'][k]-old['measurement']['physical'][k]) for k in ('d0','dp','dc','da','ep','ec','ea'))
    if error>1e-5 or cell['physical']['qualified']!=old['measurement']['physical']['qualified']:
        raise RuntimeError(f'Original nonlinear diagonal mismatch: {error}')
    baseline_error=abs(cell['logits']['baseline']-donor['baseline']['logit'])
    if baseline_error>1e-6:raise RuntimeError('Unmasked diagonal mismatch')
    ref=channels.project(receiver,donor['inputs']['0'])
    boundary=nonlinear.boundary(receiver,ref,ref,6);anchor=nonlinear.make_anchor(receiver,boundary)
    coefficients=nonlinear.coefficients(receiver,boundary,anchor)
    w=geometry.effective_weights(receiver,ref,coefficients,donor['paths'],172)
    d=np.asarray([donor['delta'][p['group']][p['row']].double().numpy() for p in donor['paths']])
    affine=old['measurement']['affine']
    assert identity(donor['paths'])==identity(affine['paths'])
    vector_error=max(float(np.max(abs(w-np.asarray(affine['weights'])))),float(np.max(abs(d-np.asarray(affine['deltas'])))))
    if vector_error>1e-5:raise RuntimeError(f'Original vector diagonal mismatch: {vector_error}')
    return {'physical':error,'unmasked':baseline_error,'vectors':vector_error}


def run(ds, smoke=False):
    verify_lock();origin.setup(20261015)
    plan=origin.read_plan(ds);_,data,ngh,cls=origin.data_for(ds)
    finder=build_neighbor_finder(data.events,ngh)
    diagnostics=json.loads((BASE/f'results/{ds}_training_origin_diagnostics.json').read_text())
    output=RUN/f'{ds}_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():raise RuntimeError('Output exists')
    result={'dataset':ds,'lock_sha256':sha256_file(LOCK),'started_at':datetime.now(timezone.utc).isoformat(),'seeds':{}}
    for seed in SEEDS:
        models=models_for(ds,seed,data,finder,cls);previous=old_rows(diagnostics,seed);rows=[]
        for index,case in enumerate(plan['cases'][:2] if smoke else plan['cases']):
            old={s:previous[s][index] for s in STATES}
            assert all(o['target_event_id']==case['probe']['target']['event_id'] and o['event']==case['event'] for o in old.values())
            factors={r:factor_case(old[r]['measurement']['affine'],old['N']['measurement']['affine'],case['focal_name']) for r in ('I','S')}
            donors={s:bundle(models[s],case) for s in STATES}
            assert all(identity(donors[s]['paths'])==identity(donors['I']['paths']) for s in STATES)
            cells={}
            for donor,receiver in itertools.product(STATES,repeat=2):
                cell=hybrid(models[receiver],donors[donor],case)
                if donor==receiver:cell['diagonal_errors']=check_diagonal(models[receiver],donors[donor],case,old[donor],cell)
                cells[f'{donor}/{receiver}']=cell
            rows.append({'target_event_id':case['probe']['target']['event_id'],'event':case['event'],
                         'factors':factors,'hybrids':cells})
            if (index+1)%8==0 or smoke:print(json.dumps({'dataset':ds,'seed':seed,'completed_queries':index+1}),flush=True)
        result['seeds'][str(seed)]=rows
        del models
    result['finished_at']=datetime.now(timezone.utc).isoformat();save(output,result)


def summarize(outputs):
    summary={'datasets':{}}
    for ds,out in outputs.items():
        contrasts={}
        for ref in ('I','S'):
            seeds={}
            for seed,rows in out['seeds'].items():
                defined=[r['factors'][ref] for r in rows if r['factors'][ref]['defined']]
                factor={m:np.mean([r['shapley'][m] for r in defined],axis=0).tolist() for m in ('C','strong')}
                revert={m:np.mean([r['final_minus_revert'][m] for r in defined],axis=0).tolist() for m in ('C','strong')}
                hybrid_values={m:{} for m in ('qualified','C_native')}
                for bits in range(4):
                    donor='N' if bits&1 else ref;receiver='N' if bits&2 else ref
                    cells=[r['hybrids'][f'{donor}/{receiver}'] for r in rows]
                    for m in hybrid_values:
                        hybrid_values[m][bits]=float(np.mean([c['physical']['qualified'] if m=='qualified' else c[m] for c in cells]))
                seeds[seed]={'coverage':len(defined),'factor_shapley':factor,'final_minus_revert':revert,
                             'factor_endpoints':{m:[float(np.mean([r['cells'][b][m] for r in defined])) for b in ('0','7')] for m in ('C','strong')},
                             'native_values':{m:{str(k):v for k,v in values.items()} for m,values in hybrid_values.items()},
                             'native_shapley':{m:shapley(values,2) for m,values in hybrid_values.items()}}
            contrasts[ref]={'seeds':seeds}
        summary['datasets'][ds]=contrasts
    gates={'factors':{},'native_modules':{}}
    for j,(name,metric) in enumerate((('direction','C'),('magnitude','strong'),('history','C'))):
        per={}
        for ref in ('I','S'):
            checks={}
            for ds,contrasts in summary['datasets'].items():
                rows=list(contrasts[ref]['seeds'].values());v=[r['factor_shapley'][metric][j] for r in rows]
                checks[ds]={'values':v,'mean':float(np.mean(v)),'pass':bool(all(r['coverage']>=24 for r in rows) and min(v)>0 and np.mean(v)>=.05)}
            per[ref]={'datasets':checks,'pass':all(c['pass'] for c in checks.values())}
        gates['factors'][name]={'contrasts':per,'pass':all(c['pass'] for c in per.values())}
    for j,name in enumerate(('interface','upper')):
        per={}
        for metric in ('qualified','C_native'):
            comparisons={}
            for ref in ('I','S'):
                checks={}
                for ds,contrasts in summary['datasets'].items():
                    v=[r['native_shapley'][metric][j] for r in contrasts[ref]['seeds'].values()]
                    checks[ds]={'values':v,'mean':float(np.mean(v)),'pass':bool(min(v)>0 and np.mean(v)>=.05)}
                comparisons[ref]={'datasets':checks,'pass':all(c['pass'] for c in checks.values())}
            per[metric]={'contrasts':comparisons,'pass':all(c['pass'] for c in comparisons.values())}
        gates['native_modules'][name]=per
    summary['gates']=gates
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','smoke','run','analyze'));p.add_argument('--dataset',choices=('wikipedia','reddit'));a=p.parse_args()
    if a.stage=='prepare':prepare()
    elif a.stage=='analyze':
        verify_lock();save(RUN/'analysis.json',summarize({ds:json.loads((RUN/f'{ds}_outcomes.json').read_text()) for ds in ('wikipedia','reddit')}))
    else:run(a.dataset,a.stage=='smoke')
