"""Collect shared state-cache manifests and report measured broad-sentinel interactions."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def main():
    prep=[json.loads(p.read_text()) for p in sorted((ROOT/'contexts').glob('seed*/prepare.json'))]
    (ROOT/'CHECKPOINT_MANIFEST.json').write_text(json.dumps([p['checkpoint'] for p in prep],indent=2)+'\n')
    pd.DataFrame([dict(seed=p['checkpoint']['seed'],**{k:v for k,v in p.items() if k!='checkpoint'}) for p in prep]).to_csv(ROOT/'tables/native_cache_cost.csv',index=False)
    original=pd.concat([pd.read_csv(p,dtype={'mask':str}) for p in sorted((ROOT/'tables').glob('broad_effects_*.csv'))])
    rows=[]
    for _,g in original.groupby(['split','seed','query']):
        p=g.iloc[0]
        r={k:p[k] for k in ('split','query','seed','deep','direct','min_depth','max_depth','states','commits','build_s')}
        a=g.set_index('mask').effect
        for pair,two in [('deep_deep','110'),('deep_direct_a','101'),('deep_direct_b','011')]:
            ids=[i for i,b in enumerate(two) if b=='1']
            singles=[''.join('1' if i==j else '0' for i in range(3)) for j in ids]
            if two not in a or any(i not in a for i in singles):continue
            interaction=sum(a[i] for i in singles)-a[two]
            rows.append(dict(**r,pair=pair,first_singleton=a[singles[0]],second_singleton=a[singles[1]],
                             joint_effect=a[two],I=interaction,absolute_I=abs(interaction)))
    pairs=pd.DataFrame(rows)
    scale=np.maximum(abs(pairs.joint_effect),abs(pairs.first_singleton)+abs(pairs.second_singleton))
    pairs['material']=pairs.absolute_I>np.maximum(1e-6,.1*scale)
    pairs['scope']=np.where(pairs.pair=='deep_deep','within_deep','cross_depth')
    pairs.to_csv(ROOT/'tables/broad_pair_interactions.csv',index=False)
    statistics=[]
    for (split,scope),g in pairs.groupby(['split','scope']):
        tab=g.groupby('query')[['I','absolute_I','material']].mean()
        for key in tab.columns:
            x=tab[key].to_numpy()
            draws=np.array(list(itertools.product(range(len(x)),repeat=len(x))))
            low,high=np.quantile(np.mean(x[draws],axis=1),[.025,.975])
            statistics.append(dict(split=split,scope=scope,metric=key,queries=len(x),pair_seed_records=len(g),
                                   mean=x.mean(),lower=low,upper=high))
    pd.DataFrame(statistics).to_csv(ROOT/'tables/broad_cluster_intervals.csv',index=False)

if __name__=='__main__':
    main()
