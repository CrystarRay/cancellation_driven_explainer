import itertools
import json
import resource
import time
from types import FunctionType

import numpy as np
import torch

from core import (HERE,PARENT,SEED,BUDGETS,GEOMETRY_METHODS,Host,write,sha,verify,
                  native_select,qualify_selection,node_gradients,bases_from_gradients)


def squared_error(reference,selected):
    return (np.asarray(selected)-reference)**2


# Same qualified exact search kernel, with an isolated objective dictionary.
# This does not change the original module or native MemExplainer's KL loss.
mse_select=FunctionType(native_select.__code__,dict(native_select.__globals__,
                       kl_from_logits=squared_error),name='mse_select')


def target_gradient(h,case,base,rows):
    x=base[rows].detach().clone().requires_grad_(True)
    z=h.logit(case,base.index_copy(0,torch.from_numpy(rows),x))
    return float(z.detach()),torch.autograd.grad(z,x)[0].numpy()


def partners(h,node,case,known,users,pages,held_pairs):
    source_role=node in set(h.events.u)
    universe=pages if source_role else users
    historic=set(known.get(node,()))
    allowed=lambda partner: ((node,int(partner)) if source_role else (int(partner),node)) not in held_pairs
    past=np.array(sorted(p for p in historic if allowed(p)),dtype=np.int64)
    novel=np.array(sorted(p for p in universe-historic if allowed(p)),dtype=np.int64)
    rng=np.random.default_rng(SEED+case['event']*10000+node)
    k=min(16,len(past));chosen=np.r_[rng.choice(past,k,replace=False),rng.choice(novel,64-k,replace=False)]
    sources=np.full(64,node) if source_role else chosen
    destinations=chosen if source_role else np.full(64,node)
    assert len(set(chosen))==64
    assert not set(zip(sources.tolist(),destinations.tolist()))&held_pairs
    return sources.astype(np.int64),destinations.astype(np.int64),{'node':node,'source_role':source_role,
            'historical_count':k,'sources':sources.tolist(),'destinations':destinations.tolist()}


def main():
    verify('SOURCE_LOCK.json')
    started=time.perf_counter();groups=json.loads((HERE/'CASES.json').read_text())['groups']
    candidates=json.loads((HERE/'CANDIDATES.json').read_text())['cases']
    held_pairs={(c['source'],c['destination']) for group in groups for c in group['cases']}
    toy=qualify_selection();rng=np.random.default_rng(SEED)
    for trial in range(8):
        c=rng.normal(size=12);target=float(rng.normal())
        for k in BUDGETS:
            keep,value=mse_select(list(range(1,13)),c,target,k)
            brute=min(float((c[list(ids)].sum()-target)**2) for ids in itertools.combinations(range(12),k))
            assert abs(value-brute)<1e-10
            toy.append({'objective':'squared_error','trial':trial,'k':k,'error':abs(value-brute)})
    write(HERE/'SOLVER_QUALIFICATION.json',{'checks':toy,'all_pass':True})
    source_lock={str(HERE/name):sha(HERE/name) for name in
                 ['core.py','prepare.py','native_stage.py','native_bounded_stage.py','bounded_trace.py','fit.py','evaluate.py']}
    source_lock.update({str(HERE/'PROTOCOL.md'):sha(HERE/'PROTOCOL.md'),str(HERE/'CASES.json'):sha(HERE/'CASES.json')})
    write(HERE/'FIT_SOURCE_LOCK.json',{'files':source_lock})
    audits=[];costs=[]
    for group in groups:
        h=Host(PARENT/'frozen_model.pth',stop=group['stop'])
        past=h.events.iloc[:h.stop];users=set(map(int,past.u));pages=set(map(int,past.i));known={}
        for node,frame in past.groupby('u'):known[int(node)]=set(map(int,frame.i))
        for node,frame in past.groupby('i'):known[int(node)]=set(map(int,frame.u))
        for case in group['cases']:
            begin=time.perf_counter();events=candidates[case['id']]
            native=json.loads((HERE/'native'/f"{case['id']}.json").read_text())
            zref=native['logit'];measurement_begin=time.perf_counter()
            with torch.no_grad():
                base=h.replay_selected(events).detach().clone()
                true_base=h.replay_selected(events,native=True)
                base_error=float((base-true_base).abs().max());assert base_error==0.
                with h.selected_neighbors(events):zbase=float(h.logit(case,base))
                frame=h.events.iloc[np.asarray(events)-1]
                rows=np.unique(np.r_[frame.u,frame.i,case['source'],case['destination']]).astype(np.int64)
                deltas=[];direct=[]
                for index,event in enumerate(events):
                    kept=[e for e in events if e!=event]
                    memory=h.replay_selected(kept)
                    deltas.append((memory[rows]-base[rows]).numpy())
                    if index==0:
                        true_single=h.replay_selected(kept,native=True)
                        singleton_error=float((memory-true_single).abs().max());assert singleton_error==0.
                    with h.selected_neighbors(kept):direct.append(float(h.logit(case,base))-zbase)
            deltas=np.stack(deltas);direct=np.array(direct)
            with h.selected_neighbors(events):
                z,g=target_gradient(h,case,base,rows);assert abs(z-zbase)<1e-10
                finder=h.model.neighbor_finder
                neighbours,_,_=finder.get_temporal_neighbor(np.array([case['source'],case['destination']]),
                                      np.full(2,case['timestamp']),n_neighbors=10)
                reads=sorted(set([case['source'],case['destination']]+neighbours.ravel().tolist())-{0})
                assert np.max(np.abs(g[~np.isin(rows,reads)]),initial=0.)<1e-12
                fd=[];random=np.random.default_rng(SEED+case['event'])
                norm=max(1.,float(torch.linalg.vector_norm(base[rows])))
                with torch.no_grad():
                    for direction_id in range(3):
                        d=random.normal(size=g.shape);d/=np.linalg.norm(d);ad=float(np.sum(g*d));values=[ad]
                        for relative in [1e-5,3e-6]:
                            eps=relative*norm;delta=torch.from_numpy(d)*eps
                            plus=base.index_copy(0,torch.from_numpy(rows),base[rows]+delta)
                            minus=base.index_copy(0,torch.from_numpy(rows),base[rows]-delta)
                            values.append((float(h.logit(case,plus))-float(h.logit(case,minus)))/(2*eps))
                        error=max(values)-min(values);tolerance=1e-7+.005*max(map(abs,values))
                        fd.append({'direction':direction_id,'values':values,'error':error,'tolerance':tolerance,'pass':error<=tolerance})
                measurements_seconds=time.perf_counter()-measurement_begin
                geometry_begin=time.perf_counter();projected={name:np.zeros_like(g) for name in GEOMETRY_METHODS}
                projected['target_gradient']=g.copy();fit_arrays={};node_info=[]
                for block_index,node in enumerate(reads):
                    src,dst,info=partners(h,node,case,known,users,pages,held_pairs)
                    fitted_logits,gs=node_gradients(h,base,node,src,dst,case['timestamp'])
                    with torch.no_grad():
                        scalar=float(h.logit({'source':int(src[0]),'destination':int(dst[0]),'timestamp':case['timestamp']},base))
                    assert abs(scalar-fitted_logits[0])<1e-10
                    bases,check,spectrum=bases_from_gradients(gs,SEED+case['event']*10000+node)
                    position=int(np.where(rows==node)[0][0])
                    for name,basis in bases.items():projected[name][position]=basis@(basis.T@g[position])
                    fit_arrays[f'gradients_{node}']=gs
                    fit_arrays[f'logits_{node}']=fitted_logits
                    info.update(check);info['spectrum']=spectrum.tolist();info['batch_scalar_error']=abs(scalar-fitted_logits[0])
                    node_info.append(info)
                    if (block_index+1)%8==0:
                        print(json.dumps({'stage':'geometry_block','case':case['id'],'done':block_index+1,
                                          'total':len(reads),'seconds':time.perf_counter()-started}),flush=True)
            geometry_seconds=time.perf_counter()-geometry_begin
            response={name:direct+np.einsum('erd,rd->e',deltas,gradient) for name,gradient in projected.items()}
            selections={};selection_times={};offset=zbase-zref
            for method,values in response.items():
                selection_begin=time.perf_counter();selected={};target=offset+values.sum()
                for k in BUDGETS:
                    kept,score=mse_select(events,values,target,k)
                    mask=np.isin(events,kept);error=offset+values[~mask].sum()
                    assert abs(error**2-score)<1e-8*max(1.,score)
                    selected[str(k)]={'events':kept,'score':score,'predicted_logit':float(zref+error)}
                selections[method]=selected;selection_times[method]=time.perf_counter()-selection_begin
            selection_begin=time.perf_counter();contributions=np.array([native['contributions'][str(e)] for e in events])
            selections['memexplainer_native']={}
            for k in BUDGETS:
                kept,score=native_select(events,contributions,zref,k)
                selections['memexplainer_native'][str(k)]={'events':kept,'score':score,
                    'predicted_logit':float(contributions[np.isin(events,kept)].sum())}
            selection_times['memexplainer_native']=time.perf_counter()-selection_begin
            selections['recency']={str(k):{'events':events[-min(k,len(events)):],'score':None,'predicted_logit':None} for k in BUDGETS}
            capture={name:float(np.sum(gradient**2)/max(np.sum(g*g),1e-300)) for name,gradient in projected.items()}
            assert all(-1e-10<=v<=1+1e-10 for v in capture.values())
            np.savez_compressed(HERE/'fits'/f"{case['id']}.npz",events=events,rows=rows,base_rows=base[rows].numpy(),
                  deltas=deltas,direct=direct,target_gradient=g,base_logit=zbase,original_logit=zref,
                  **{f'gradient_{name}':value for name,value in projected.items()},
                  **{f'response_{name}':value for name,value in response.items()})
            np.savez_compressed(HERE/'geometry'/f"{case['id']}.npz",**fit_arrays)
            write(HERE/'geometry'/f"{case['id']}.json",{'case':case,'nodes':node_info,'target_capture':capture})
            write(HERE/'selections'/f"{case['id']}.json",{'case':case,'methods':selections,'candidate_count':len(events),
                        'original_logit':zref,'base_logit':zbase})
            audits.append({'case':case['id'],'candidate_base_error':base_error,'singleton_error':singleton_error,
                           'fd':fd,'read_nodes':len(reads),'target_capture':capture})
            costs.append({'case':case['id'],'shared_measurement_seconds':measurements_seconds,
                          'partner_geometry_seconds':geometry_seconds,'selection_seconds':selection_times,
                          'total_seconds':time.perf_counter()-begin})
            print(json.dumps({'stage':'fit_case_complete','case':case['id'],'candidates':len(events),'blocks':len(reads),
                              'case_seconds':time.perf_counter()-begin,'seconds':time.perf_counter()-started}),flush=True)
            assert time.perf_counter()-started<5400,'Prespecified90-minute compute cap reached'
    write(HERE/'FIT_AUDIT.json',{'cases':audits,'fd_passed':sum(d['pass'] for a in audits for d in a['fd']),
          'fd_total':sum(len(a['fd']) for a in audits),'seconds':time.perf_counter()-started,
          'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
    write(HERE/'COSTS.json',{'cases':costs})
    verify('SOURCE_LOCK.json');verify('FIT_SOURCE_LOCK.json')
    locked={str(p):sha(p) for folder in ['selections','fits','geometry'] for p in (HERE/folder).glob('*')}
    for p in [HERE/'PROTOCOL.md',HERE/'CASES.json',HERE/'CANDIDATES.json',HERE/'FIT_SOURCE_LOCK.json',PARENT/'frozen_model.pth']:
        locked[str(p)]=sha(p)
    write(HERE/'SELECTION_LOCK.json',{'files':locked,'all60_queries_locked_before_any_selected_history_outcome':True})


if __name__=='__main__':main()
