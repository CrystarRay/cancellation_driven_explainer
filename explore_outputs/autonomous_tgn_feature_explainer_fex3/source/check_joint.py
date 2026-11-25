"""Independent asymmetric joint perturbation against full native replay (first dev target)."""
import json
import numpy as np
import pandas as pd
import torch
from model_data import ROOT, Dataset, model, empty, replay_step, native, load_context

def main():
    q=pd.read_csv(ROOT/'cohort.csv').query('split=="dev"').iloc[0].to_dict()
    k=int(q['batch']);seed=11;d=Dataset()
    net,_=model(d,seed,1985,'cpu')
    groups=d.train_batches+d.val_batches+d.batches(d.test)
    net.set_neighbor_finder(d.finder(pd.concat([d.train,d.val,d.test])))
    mem,last=empty(net)
    with torch.no_grad():
        for group in groups[:k-1]:mem,last=replay_step(net,mem,last,group)
        fn=load_context(seed,int(q['query']),2)
        # Independently perturb each row along a different non-collinear direction.
        rng=np.random.default_rng(82319)
        shifts=rng.normal(size=(2,172))
        shifts*= (np.array([.37,1.13])/np.linalg.norm(shifts,axis=1))[:,None]
        x=fn.x.reshape(2,172)+torch.from_numpy(shifts)
        compact=fn(x.reshape(1,-1)).item()
        net.edge_raw_features[list(fn.events)]=x
        cf,_=replay_step(net,mem,last,groups[k-1]);measured=native(net,cf,q)
    err=abs(measured-compact)
    out=dict(seed=seed,query=int(q['query']),events=fn.events,compact=compact,native=measured,absolute_error=err,qualified=err<1e-8)
    (ROOT/'contexts/asymmetric_joint_check.json').write_text(json.dumps(out,indent=2)+'\n')
    assert out['qualified']
if __name__=='__main__':main()
