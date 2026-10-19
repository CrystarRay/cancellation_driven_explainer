"""Norm-preserving history/readout direction factorial in shared TGAT hidden space."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import subprocess
import tarfile
import time

import numpy as np
import torch

from . import cancellation_channels as channels
from . import cancellation_nonlinearity as nonlinear
from . import exact_cancellation as exact
from .data import load_config
from .gate_clock import capture_gate
from .history_prediction import _load, _probe
from .model import sha256_file
from .path_direction import BASE, ROOT, local_changes
from .tgat_why import _save

RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_geometry'
PROTOCOL=BASE/'PREREG_TGAT_CANCELLATION_GEOMETRY.md'
LOCK=RESULTS/'tgat_cancellation_geometry_lock.json'
ARMS=('actual','same_history_direction','same_readout_direction','both_same')
EPS=1e-12


def effective_weights(frozen,reference,coeffs,paths,width):
    """Each row reads ONE first-layer hidden vector in the common encoder space."""
    mh=frozen.model.attn_model_list[-1].multi_head_target
    fc=mh.fc.weight.detach().cpu().double().numpy()
    value=mh.w_vs.weight[:,:width].detach().cpu().double().numpy()
    weights=[]
    for path in paths:
        side=path['group']//2
        gz=coeffs[side*2].detach().cpu().double().numpy().reshape(-1)
        gr=coeffs[side*2+1].detach().cpu().double().numpy().reshape(-1)
        if path['group']%2==0:
            w=gz[:width]+gr
        else:
            projected=(gz@fc).reshape(mh.n_head,mh.d_v)
            alpha=reference[side]['alpha'][:,0,path['row']].detach().cpu().double().numpy()
            w=((projected*alpha[:,None]).reshape(-1))@value
        weights.append(w)
    return np.asarray(weights,dtype=np.float64).reshape(-1,width)


def alternate_donor(planned,event):
    row=planned['events'][str(event)]
    common={p['name'] for p in row['new_paths']}
    candidates=[p for p in row['paths'] if p['name']!=row['focal_name'] and p['name'] in common]
    return min(candidates,key=lambda p:(-p['delta_norm'],p['group'],p['row']))['name'] if candidates else None


def unify_directions(weights,deltas,donor):
    wn,dn=np.linalg.norm(weights,axis=1),np.linalg.norm(deltas,axis=1)
    if donor is None or wn[donor]<=EPS or dn[donor]<=EPS:return None
    uw,ud=weights[donor]/wn[donor],deltas[donor]/dn[donor]
    result={}
    for arm in ARMS:
        w=wn[:,None]*uw if arm in ('same_readout_direction','both_same') else weights.copy()
        d=dn[:,None]*ud if arm in ('same_history_direction','both_same') else deltas.copy()
        terms=np.einsum('ij,ij->i',w,d)
        if arm=='both_same':terms=wn*dn*float(uw@ud)
        # Q is symmetric and maps each original readout unit vector to the donor.
        # Thus w_original dot Q*d == w_unified dot d, with no norm change.
        realized=d.copy()
        if arm in ('same_readout_direction','both_same'):
            for j,norm in enumerate(wn):
                if norm==0:continue
                v=weights[j]/norm-uw
                vv=float(v@v)
                if vv>1e-24:realized[j]-=2*v*float(v@realized[j])/vv
        result[arm]={'weights':w,'deltas':d,'terms':terms,'realized':realized}
    return result


def record(d0,terms,focal,eligible):
    ep=float(terms[focal]) if focal is not None else 0.
    ec=float(np.sum(terms)-ep)
    ea=ep+ec
    result=exact.cancellation_record(d0,d0+ep,d0+ec,d0+ea,eligible)
    result['sign_opposition']=bool(ep*ec<0)
    result['projection_budget']=abs(ep)+abs(ec)
    result['normalized_cancellation']=(abs(ep)+abs(ec)-abs(ea))/(abs(ep)+abs(ec)) if abs(ep)+abs(ec)>EPS else 0.
    return result


def norm_error(original,changed):
    old=np.linalg.norm(original,axis=1);new=np.linalg.norm(changed,axis=1)
    return float(np.max(np.abs(new-old)/np.maximum(old,EPS))) if len(old) else 0.


def evaluate_case(frozen,planned,prior,vector_store):
    probe=_probe(planned['probe'])
    result={'target_event_id':probe.target.event_id,'contexts':{}}
    errors=dict.fromkeys(('unmasked_identity','prior_affine','norm_preservation','focal_invariance',
        'householder_equivalence','sum_interaction','native_clamps','native_injected_norm'),0.)
    for context,windows in zip(('old','new'),planned['windows']):
        baseline=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
        base=channels.project(frozen,exact.route_inputs(frozen,baseline))
        base_boundary=nonlinear.boundary(frozen,base,base,6)
        base_anchor=nonlinear.make_anchor(frozen,base_boundary)
        errors['unmasked_identity']=max(errors['unmasked_identity'],abs(float(nonlinear.readout(frozen,base_boundary,base_anchor,7)[0])-baseline['logit']))
        changes=local_changes(frozen,baseline,planned['panel'])
        rows={}
        for event in planned['panel']:
            key=str(event)
            inputs=exact.route_inputs(frozen,baseline,event)
            reference=channels.project(frozen,inputs)
            ref_boundary=nonlinear.boundary(frozen,reference,reference,6)
            anchor=nonlinear.make_anchor(frozen,ref_boundary)
            coeffs=nonlinear.coefficients(frozen,ref_boundary,anchor)
            width=baseline['top'][0]['src'].shape[-1]
            if any(g['local'].shape[-1]!=width for g in baseline['lower']):
                raise RuntimeError('Physical packets do not share hidden dimensions')
            paths=exact.physical_paths(baseline,event,changes[event])
            focal_name=planned['events'][key]['focal_name']
            focal=next((j for j,p in enumerate(paths) if p['name']==focal_name),None)
            eligible=len(paths)>=2 and focal is not None
            weights=effective_weights(frozen,reference,coeffs,paths,width)
            deltas=np.asarray([changes[event][p['group']][p['row']].double().numpy() for p in paths],dtype=np.float64).reshape(-1,width)
            indices=[]
            for j,path in enumerate(paths):
                index=len(vector_store['weights'])
                vector_store['weights'].append(weights[j]);vector_store['deltas'].append(deltas[j])
                indices.append({'vector_index':index,'name':path['name'],'group':path['group'],'row':path['row']})
            d0=baseline['logit']-anchor['logit']
            actual=record(d0,np.einsum('ij,ij->i',weights,deltas),focal,eligible)
            old=prior['contexts'][context][key]['modes']['fixed_attention']['cells']['7']
            for name in ('d0','dp','dc','da','ep','ec','ea'):
                errors['prior_affine']=max(errors['prior_affine'],abs(actual[name]-old[name]))
            if actual['qualified']!=old['qualified']:raise RuntimeError('Affine qualification changed during common-space reconstruction')
            names={'focal':focal_name,'alternate':alternate_donor(planned,event)}
            donor_rows={}
            for scheme,name in names.items():
                donor=next((j for j,p in enumerate(paths) if p['name']==name),None)
                interventions=unify_directions(weights,deltas,donor)
                if interventions is None:
                    if scheme=='focal' and actual['qualified']:raise RuntimeError('Qualified focal has undefined direction')
                    donor_rows[scheme]={'donor_name':name,'defined':False,'cells':{}}
                    continue
                cells={}
                for arm,changed in interventions.items():
                    cells[arm]=record(d0,changed['terms'],focal,eligible)
                    for before,after in ((weights,changed['weights']),(deltas,changed['deltas']),(deltas,changed['realized'])):
                        errors['norm_preservation']=max(errors['norm_preservation'],norm_error(before,after))
                    budget=max(1.,float(np.sum(np.abs(changed['terms']))))
                    realized_terms=np.einsum('ij,ij->i',weights,changed['realized'])
                    errors['householder_equivalence']=max(errors['householder_equivalence'],float(np.max(np.abs(realized_terms-changed['terms'])))/budget if len(paths) else 0.)
                    errors['sum_interaction']=max(errors['sum_interaction'],abs(cells[arm]['interaction'])/budget)
                    if scheme=='focal':
                        errors['focal_invariance']=max(errors['focal_invariance'],abs(cells[arm]['ep']-actual['ep'])/budget)
                    if arm=='both_same' and cells[arm]['sign_opposition']:raise RuntimeError('Both-common has opposing signed terms')
                    if event in planned['diagnostic_ids']:
                        injected=[torch.zeros_like(v) for v in changes[event]]
                        cast=changed['realized'].astype(np.float32)
                        errors['native_injected_norm']=max(errors['native_injected_norm'],norm_error(deltas,cast.astype(np.float64)))
                        for subset in ('p','c','a'):
                            for j,path in enumerate(paths):
                                use=subset=='a' or (j==focal if subset=='p' else j!=focal)
                                injected[path['group']][path['row']]=torch.from_numpy(cast[j]) if use else 0.
                            changed_inputs=exact.route_inputs(frozen,baseline,event,injected)
                            native=nonlinear.native_score(frozen,probe,windows,baseline,event,changed_inputs,reference,anchor,6,7)
                            expected=baseline['logit']-cells[arm]['d'+subset]
                            errors['native_clamps']=max(errors['native_clamps'],abs(native-expected))
                donor_rows[scheme]={'donor_name':name,'defined':True,'cells':cells}
            rows[key]={'physical_eligible':eligible,'focal_name':focal_name,'paths':indices,'actual':actual,'donors':donor_rows}
        result['contexts'][context]=rows
    for name,value in errors.items():
        bound=1e-6 if name=='unmasked_identity' else (1e-10 if name in ('norm_preservation','focal_invariance','householder_equivalence','sum_interaction') else 1e-5)
        if value>bound:raise RuntimeError(f'Geometry identity {name}={value},bound={bound}')
    result['maximum_errors']=errors
    return result


def hashes(dataset):
    config=load_config(ROOT/f'configs/{dataset}_full_panel.yaml')
    files=[*sorted((ROOT/'src/sampling_cliff').glob('*.py')),*sorted((ROOT/'tests').glob('*.py')),
        *sorted((ROOT/'vendor').rglob('*.py')),PROTOCOL,RUN/'command.sh',RUN/'idea_card.md',RUN/'variant_spec.json',
        ROOT/f'configs/{dataset}_full_panel.yaml',RESULTS/f'{dataset}_cancellation_channels_plans.json',
        *[RESULTS/f'{dataset}_cancellation_nonlinearity_{s}_outcomes.json' for s in ('development','replication')],
        BASE/'runs/tgat_cancellation_nonlinearity/run_summary.json']
    files += [ROOT/config['paths'][k] for k in ('events','node_features','edge_features','checkpoint')]
    return {str(p.relative_to(ROOT)):sha256_file(p) for p in dict.fromkeys(files)}


def lock():
    if LOCK.exists():raise RuntimeError('Never overwrite geometry lock')
    result={'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha256_file(PROTOCOL),
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'datasets':{}}
    for dataset in ('wikipedia','reddit'):
        source=hashes(dataset)
        result['datasets'][dataset]={'provenance':source,'case_count':200}
        with tarfile.open(RESULTS/f'{dataset}_cancellation_geometry_sources.tar.gz','w:gz') as archive:
            for relative in source:
                p=ROOT/relative
                if p.suffix not in ('.npy','.csv','.pth'):archive.add(p,arcname=relative)
    _save(LOCK,result)


def evaluate(dataset,split,smoke=False):
    locked=json.loads(LOCK.read_text())
    if sha256_file(PROTOCOL)!=locked['protocol_sha256']:raise RuntimeError('Geometry protocol changed')
    for relative,digest in locked['datasets'][dataset]['provenance'].items():
        if sha256_file(ROOT/relative)!=digest:raise RuntimeError(f'Locked geometry source/asset changed:{relative}')
    plans=json.loads((RESULTS/f'{dataset}_cancellation_channels_plans.json').read_text())[split]
    prior=json.loads((RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_outcomes.json').read_text())['cases']
    _,_,frozen=_load(dataset)
    output=RESULTS/f'{dataset}_cancellation_geometry_{split}_{"smoke2" if smoke else "outcomes"}.json'
    if output.exists():raise RuntimeError('Never overwrite geometry outcomes')
    store={'weights':[],'deltas':[]}
    result={'dataset':dataset,'split':split,'lock_sha256':sha256_file(LOCK),'cases':[]}
    start=time.monotonic()
    for index,planned in enumerate(plans[:2] if smoke else plans):
        if prior[index]['target_event_id']!=planned['probe']['target']['event_id']:raise RuntimeError('Case alignment')
        result['cases'].append(evaluate_case(frozen,planned,prior[index],store))
        if (index+1)%10==0:
            print(json.dumps({'stage':'geometry','dataset':dataset,'split':split,'completed':index+1,'seconds':time.monotonic()-start}),flush=True)
            _save(str(output)+'.progress.json',result)
    vectors=output.with_suffix('.vectors.npz')
    np.savez_compressed(vectors,weights=np.stack(store['weights']),deltas=np.stack(store['deltas']))
    result['vectors_file']=str(vectors.relative_to(ROOT));result['vectors_sha256']=sha256_file(vectors)
    result['elapsed_seconds']=time.monotonic()-start
    _save(output,result)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('lock','evaluate'))
    p.add_argument('--dataset',choices=('wikipedia','reddit'));p.add_argument('--split',choices=('development','replication'))
    p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.stage=='lock':lock()
    else:evaluate(a.dataset,a.split,a.smoke)

if __name__=='__main__':main()
