"""Evaluate the registered development criteria and seal the baseline-only run."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from workload import ROOT, panels, digest, dump

def main():
    names=('singletons','observed','midpoint'); records=[]
    for q in sorted(set(p['query'] for p in panels('dev'))):
        error=np.zeros(3);effect=0.;count=0;cost=np.zeros(3);exact_cost=0.;cross=material=0
        for p in [p for p in panels('dev') if p['query']==q]:
            folder=ROOT/'runs/dev'/str(q)/'seed11'/p['panel']
            z=np.load(folder/'predictions.npz');y=np.load(folder/'exact.npz')['effects'];b=z['bits'];ok=z['novel']
            ix=b[:,:8].any(1)&b[:,8:].any(1)&ok
            large=abs(y-z['singletons'])>np.maximum(1e-6,.1*np.maximum(abs(y),b@abs(z['singletons_credit'])))
            cross+=ix.sum();material+=(ix&large).sum()
            costdata=pd.read_csv(folder/'attribution_cost.csv').set_index('method')
            build=json.loads((folder/'seal.json').read_text())['build']
            exact_cost+=build+json.loads((folder/'cost.json').read_text())['batched']
            count+=ok.sum();effect+=abs(y[ok]).sum()
            for i,m in enumerate(names):
                error[i]+=abs(y[ok]-z[m][ok]).sum()
                cost[i]+=build+costdata.loc[m,'seconds']
        # Share the same seed's checkpoint/preparation cost across both dev queries.
        prep=json.loads((ROOT/'contexts/seed11/prepare.json').read_text())
        cold=prep['native_seconds']/2
        winner=int(np.argmin(error))
        records.append(dict(query=q,groups=count,cross=cross,material=material,
                       best=names[winner],best_ratio=error[winner]/max(count*1e-6,effect),
                       common_inclusive_speedup=(exact_cost+cold)/(cost[winner]+cold),
                       material_fraction=material/max(1,cross)))
    df=pd.DataFrame(records);df.to_csv(ROOT/'tables/dev_gate.csv',index=False)
    criteria=[bool(df.material.sum()/df.cross.sum()>=.10),bool((df.best_ratio>.10).all()),
              bool((df.common_inclusive_speedup>=3).all())]
    assert not all(criteria), 'Development criteria passed. Method design and a separate release are required.'
    locked=['RESEARCH_QUESTION.md','locks/donors.json','locks/panels.json','locks/dev_seals.json','locks/query_census.json',
        'locks/broad_replay.json','audit/registration.md','source/workload.py','source/measure.py','source/native_h1.py','source/gate.py','tables/dev_gate.csv']
    locked.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT/'runs/dev').glob('*/*/*/exact.npz')))
    release=ROOT/'locks/release.json'
    assert not release.exists() and not list((ROOT/'runs/test').glob('*/*/*/seal.json'))
    dump(release,dict(new_method=False,criteria=criteria,hashes={p:digest(ROOT/p) for p in locked}))
    print(df.to_string(index=False))
if __name__=='__main__':main()
