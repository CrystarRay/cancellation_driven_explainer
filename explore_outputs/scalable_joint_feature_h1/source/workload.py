"""Structural query panels and repeatable overlapping group workload."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
PANELS = {'proximal':(0,1), 'deep':(2,3), 'cross':(0,3)}
METHODS = ['observed','midpoint','singletons','ig','agop','owen','kernelshap']

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda v:v.item())+'\n')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def lock():
    sys.path.insert(0,str(EXP/'autonomous_tgn_feature_explainer_fex3/source'))
    import model_data as native
    data=native.Dataset()
    ref=native.event_reference(11).numpy()
    for seed in (29,47):
        assert np.array_equal(ref,native.event_reference(seed).numpy())
    roster=pd.read_csv(ROOT/'tables/donors.csv')
    records=[]
    for q, block in roster.groupby('query'):
        rows=block.sort_values('ordinal').to_dict('records')
        for variant, ordinals in PANELS.items():
            donors=[rows[i] for i in ordinals]
            ids=[r['event'] for r in donors]
            cols=[]
            for i,e in enumerate(ids):
                magnitude=abs(data.edge[e].astype(float)-ref)
                top=np.lexsort((np.arange(172),-magnitude))[:2]
                random=np.random.default_rng([62051,e]).choice(np.setdiff1d(np.arange(172),top),6,replace=False)
                cols.extend((172*i+np.r_[top,random]).tolist())
            rng=np.random.default_rng([84193,q,*ids])
            requests=[]
            for size in [2,4,8]:
                for group_type in ('first','second','cross'):
                    combos=[g for g in itertools.combinations(range(16),size)
                            if ('first' if g[-1]<8 else 'second' if g[0]>=8 else 'cross')==group_type]
                    kept=rng.choice(len(combos),min(len(combos),20 if group_type=='cross' else 10),replace=False)
                    for idx in kept:
                        cells=combos[idx]
                        requests.append(dict(mask=sum(1<<j for j in cells),size=size,scope=group_type))
            records.append(dict(query=q,split=donors[0]['split'],panel=variant,events=ids,columns=cols,
                                categories=[r['category'] for r in donors],depths=[r['min_depth'] for r in donors],
                                groups=requests))
    path=ROOT/'locks/panels.json'
    assert not path.exists()
    dump(path,records)

def panels(split):
    return [p for p in json.loads((ROOT/'locks/panels.json').read_text()) if p['split']==split]

if __name__=='__main__':
    lock()
