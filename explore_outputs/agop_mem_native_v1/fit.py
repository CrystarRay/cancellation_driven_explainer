import json
import time
import numpy as np
import torch
from native import HERE, Host, write, sha
from selection import native_select, beam_select


def gradient(h, case, memory, rows, kept):
    x=memory[rows].detach().clone().requires_grad_(True)
    bound=memory.index_copy(0,torch.as_tensor(rows),x)
    with h.selected_neighbors(kept):
        z=h.logit(case,bound)
        g=torch.autograd.grad(z,x)[0]
    return float(z.detach()),g.detach().numpy().reshape(-1)


def main():
    plan=json.loads((HERE/'CASES.json').read_text())
    structural=json.loads((HERE/'CANDIDATES.json').read_text())
    h=Host(HERE/'frozen_model.pth',stop=plan['stop'])
    (HERE/'selections').mkdir(exist_ok=True)
    (HERE/'fits').mkdir(exist_ok=True)
    started=time.perf_counter()
    fd=[]
    for ci,case in enumerate(plan['cases']):
        begin=time.perf_counter()
        original=json.loads((HERE/'native'/f"{case['id']}.json").read_text())
        zref=original['logit']
        events=structural['cases'][case['id']]
        assert events==sorted(map(int,original['contributions'])),case['id']
        contributions=np.array([original['contributions'][str(e)] for e in events])
        native_begin=time.perf_counter()
        native={}
        for k in range(1,6):
            kept,objective=native_select(events,contributions,zref,k)
            native[str(k)]={'events':kept,'score':objective}
        native_seconds=time.perf_counter()-native_begin
        print(json.dumps({'stage':'native_selection','id':case['id'],'n_candidates':len(events),'seconds':native_seconds}),flush=True)
        fit_begin=time.perf_counter()
        with torch.no_grad():
            base=h.replay_selected(events)
            with h.selected_neighbors(events): zbase=float(h.logit(case,base))
        if not events:
            methods={name:beam_select([],np.zeros((1,0)),zbase-zref) for name in ('agop_full','agop_rank8','mean_gradient')}
            spectrum=[]
        else:
            frame=h.events.iloc[np.asarray(events)-1]
            rows=np.unique(np.r_[frame.u.to_numpy(),frame.i.to_numpy()]).astype(np.int64)
            deltas=[]; contexts=[]; direct=[]; gradients=[]; context_logits=[]
            with torch.no_grad():
                for e in events:
                    kept=[j for j in events if j!=e]
                    memory=h.replay_selected(kept)
                    deltas.append((memory[rows]-base[rows]).numpy().reshape(-1))
                    with h.selected_neighbors(kept):
                        direct.append(float(h.logit(case,base))-zbase)
            deltas=np.asarray(deltas)
            direct=np.asarray(direct)
            rng=np.random.default_rng(20261101+case['event'])
            contexts=[events]+[[e for e in events if rng.random()<.5] for _ in range(15)]
            for kept in contexts:
                z,g=gradient(h,case,base,rows,kept)
                gradients.append(g);context_logits.append(z)
            gradients=np.asarray(gradients)
            # Central directional differences in ordinary native autograd.
            for direction_id in range(3):
                direction=rng.normal(size=(len(rows),172))
                direction/=np.linalg.norm(direction)
                step=1e-5*max(1.,float(torch.linalg.vector_norm(base[rows])))
                d=torch.from_numpy(direction)
                ad=float(gradients[0]@direction.reshape(-1))
                with torch.no_grad(),h.selected_neighbors(events):
                    plus=base.index_copy(0,torch.as_tensor(rows),base[rows]+step*d)
                    minus=base.index_copy(0,torch.as_tensor(rows),base[rows]-step*d)
                    finite=(float(h.logit(case,plus))-float(h.logit(case,minus)))/(2*step)
                err=abs(finite-ad)
                fd.append({'case':case['id'],'direction':direction_id,'autograd':ad,'finite_difference':finite,
                           'absolute_error':err,'pass':bool(err<=1e-7+.005*abs(ad)),'step':step})
            projected=gradients@deltas.T
            values,left=np.linalg.eigh(gradients@gradients.T)
            order=np.argsort(values)[::-1]
            values=values[order].clip(0);left=left[:,order]
            rank=min(8,int(np.sum(values>max(values[0],1e-300)*1e-12)))
            rank8=left[:,:rank]@(left[:,:rank].T@projected)
            responses={'agop_full':projected+direct[None,:],
                       'agop_rank8':rank8+direct[None,:],
                       'mean_gradient':projected.mean(axis=0,keepdims=True)+direct[None,:]}
            methods={name:beam_select(events,response,zbase-zref) for name,response in responses.items()}
            spectrum=(values/len(gradients)).tolist()
            np.savez_compressed(HERE/'fits'/f"{case['id']}.npz",events=events,rows=rows,
                gradients=gradients,deltas=deltas,direct=direct,projected=projected,
                spectrum=spectrum,context_logits=context_logits,base_logit=zbase,original_logit=zref)
            write(HERE/'fits'/f"{case['id']}_contexts.json",contexts)
        agop_seconds=time.perf_counter()-fit_begin
        methods['memexplainer_native']=native
        methods['recency']={str(k):{'events':sorted(events[-min(k,len(events)):]) if events else [],'score':None} for k in range(1,6)}
        write(HERE/'selections'/f"{case['id']}.json",{'case':case,'candidate_events':events,
            'native_logit':zref,'candidate_base_logit':zbase,'methods':methods,'agop_spectrum':spectrum,
            'native_selection_seconds':native_seconds,'agop_fit_selection_seconds':agop_seconds,
            'total_seconds':time.perf_counter()-begin})
        print(json.dumps({'stage':'fit','id':case['id'],'n_candidates':len(events),
                         'native_selection_seconds':native_seconds,'agop_seconds':agop_seconds}),flush=True)
    write(HERE/'FINITE_DIFFERENCES.json',{'checks':fd,'passed':sum(x['pass'] for x in fd),'total':len(fd)})
    lock={'selections':{p.name:sha(p) for p in sorted((HERE/'selections').glob('*.json'))},
          'sources':{p.name:sha(p) for p in sorted(HERE.glob('*.py'))},
          'protocol_sha256':sha(HERE/'PROTOCOL.md'),'cases_sha256':sha(HERE/'CASES.json'),
          'candidates_sha256':sha(HERE/'CANDIDATES.json'),
          'candidate_provenance_sha256':sha(HERE/'CANDIDATE_PROVENANCE.md'),
          'model_sha256':sha(HERE/'frozen_model.pth'),'seconds':time.perf_counter()-started}
    assert len(lock['selections'])==20
    write(HERE/'SELECTION_LOCK.json',lock)

if __name__=='__main__': main()
