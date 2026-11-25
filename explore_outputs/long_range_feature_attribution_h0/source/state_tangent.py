"""Observed-point recurrent tangent vs native finite feature replacement."""
import argparse
import numpy as np,pandas as pd,torch
from native_h0 import ROOT,load_context,roster,js
def run(seed,split):
    out=[];records=[];traces=[];torch.set_num_threads(1)
    for r in roster().query('split==@split').itertuples():
        fn=load_context(seed,r.query,[r.event])
        if seed==11:
            traces.append(dict(query=r.query,event=r.event,category=r.category,
                      recurrent_records=fn.trace_records,memory_reads={str(l):ix.tolist() for l,ix in fn.memix.items()},
                      attention_slots={str(l):ix.tolist() for l,ix in fn.edgeix.items()}))
        delta=fn.ref-fn.x
        cells=np.flatnonzero(np.abs(delta.numpy())>0)
        cells=cells[np.argsort(abs(delta.numpy()[cells]),kind='stable')]
        ix=np.unique(cells[np.round(np.asarray([.25,.5,.75])*(len(cells)-1)).astype(int)]) if len(cells) else []
        base=fn.x.clone().requires_grad_()
        y=fn(base[None])[0];g=torch.autograd.grad(y,base)[0]
        for coord in [-1,*ix]:
            v=delta.clone()
            if coord!=-1:
                v[:]=0;v[coord]=delta[coord]
            with torch.no_grad():
                yi,hist=fn(torch.stack((fn.x,fn.x+.01*v,fn.x+v,fn.x+1e-4*v,fn.x-1e-4*v)),return_states=True)
            nstate=len(fn.trace_records)
            if nstate:
                def states(x):return fn(x[None],return_states=True)[1][0]
                _,tang=torch.autograd.functional.jvp(states,fn.x,v)
                s0=hist[0];finite=hist[2]-s0;fd=(hist[3]-hist[4])/2e-4
                err=(fd-tang).abs().max().item()
                if err>1e-7:raise ValueError((seed,r.event,coord,'GRU-state FD',err))
                for k,tr in enumerate(fn.trace_records):
                    actual=finite[k];pred=tang[k]
                    records.append(dict(seed=seed,query=r.query,event=r.event,category=r.category,coordinate=int(coord),state_index=k,
                            batch=tr['batch'],node=tr['node'],actual_norm=actual.norm().item(),tangent_norm=pred.norm().item(),
                            error_norm=(actual-pred).norm().item(),small_dose_error_norm=((hist[1,k]-s0[k])-.01*pred).norm().item(),
                            relative_state_error=(actual-pred).norm().item()/max(actual.norm().item(),1e-15)))
            else:err=0.
            actual=(yi[2]-yi[0]).item();pred=(g@v).item()
            out.append(dict(seed=seed,query=r.query,event=r.event,category=r.category,coordinate=int(coord),states=nstate,
                            native_change=actual,gradient_change=pred,abs_logit_error=abs(actual-pred),
                            one_percent_change=(yi[1]-yi[0]).item(),one_percent_gradient_error=abs((yi[1]-yi[0]).item()-.01*pred),
                            max_tangent_fd_error=err))
    base=ROOT/'tables'
    pd.DataFrame(records).to_csv(base/f'{split}_states_{seed}.csv',index=False)
    pd.DataFrame(out).to_csv(base/f'{split}_tangents_{seed}.csv',index=False)
    if seed==11:js(ROOT/'traces'/f'{split}_active_graphs.json',traces)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('split');a=p.parse_args();run(a.seed,a.split)
