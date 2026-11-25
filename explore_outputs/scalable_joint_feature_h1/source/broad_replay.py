"""Registered cost-unbiased deepest-decile sentinel, exact three-address native subgames."""
import argparse
import hashlib
import itertools
import json
import resource
import time

import numpy as np
import pandas as pd
import torch

from native_h1 import ROOT, cone, dataset, get_context, hash_file, m3


def register():
    lock = ROOT/'locks/broad_replay.json'
    if lock.exists():
        raise FileExistsError(lock)
    qtab=pd.read_csv(ROOT/'tables/queries.csv')
    base=pd.read_csv(ROOT/'tables/donors.csv')
    extreme=pd.read_csv(ROOT/'tables/extreme_feasibility.csv')
    ref=m3.event_reference(11).numpy()
    for seed in (29,47):
        assert np.array_equal(ref,m3.event_reference(seed).numpy())
    features=dataset().edge if hasattr(dataset(),'edge') else None
    rows=[]
    # Only the observed input coordinate choice needs the original features.
    if features is None or not isinstance(features,np.ndarray) or features.ndim!=2 or features.shape[1]!=172:
        from native_h1 import net_record
        features=net_record(11)[0].edge_raw_features.numpy()
    for q in qtab[qtab.split.isin(('dev','test'))].itertuples():
        pop=pd.read_csv(ROOT/f'tables/events_{q.query}.csv.gz')
        rec=pop[pop.route=='recurrent']
        threshold=int(np.quantile(rec.min_recurrent_depth,.9,method='higher'))
        omit=set(extreme.loc[extreme['query']==q.query,'event']) | set(base.loc[base['query']==q.query,'event'])
        choices=rec[(rec.min_recurrent_depth>=threshold)&(~rec.event.isin(omit))].sort_values('event')
        g=np.random.default_rng([20261119,290819,int(q.query)])
        d=choices.iloc[g.integers(len(choices))]
        direct=int(base[(base['query']==q.query)&(base.category=='direct')].event.iloc[0])
        deep=int(d.event)
        cols=np.argsort(-np.abs(features[deep]-ref),kind='stable')[:2]
        direct_col=int(np.argmax(np.abs(features[direct]-ref)))
        blocks,_,_,n=cone(int(q.query),(deep,direct))
        rows.append(dict(query=int(q.query),split=q.split,deep=deep,direct=direct,min_depth=int(d.min_depth),
                         max_depth=int(d.max_depth),threshold=threshold,sampling_population=len(choices),
                         structural_updates=n,active_commits=len(blocks),deep_cols=cols.tolist(),direct_col=direct_col))
    lock.write_text(json.dumps(dict(design='One uniform draw per query from all recurrent-only events at or above the 90th minimum-depth percentile, excluding existing main and extremal panel donors. No compute-based filtering. Use two largest raw fitting-reference distances of that deep event and the largest of the enrolled direct donor. Enumerate all eight observed-background removal groups; compare serial and four-row batched calls, in that order. No attribution fitting. Both development queries at seed 11, all four confirmation queries at all seeds. Warm native forward budget 180 s per game, checking at batch boundaries.',games=rows),indent=2)+'\n')
    print(lock.read_text())


@torch.no_grad()
def run(split,seed):
    if split=='test' and not (ROOT/'locks/release.json').is_file():
        raise RuntimeError('Confirmation release required')
    lock=ROOT/'locks/broad_replay.json'
    rows=[];timings=[]
    for case in json.loads(lock.read_text())['games']:
        if case['split']!=split:continue
        t=time.perf_counter()
        fn=get_context(seed,case['query'],(case['deep'],case['direct']))
        build=time.perf_counter()-t
        coords=case['deep_cols']+[172+case['direct_col']]
        masks=np.array(list(itertools.product((0,1),repeat=3)),dtype=bool)
        x=fn.x.repeat(8,1)
        for i,mask in enumerate(masks):
            address=np.array(coords)[mask]
            x[i,address]=fn.ref[address]
        versions=[];info=dict(seed=seed,query=case['query'],deep=case['deep'],direct=case['direct'],split=split,
                               min_depth=case['min_depth'],max_depth=case['max_depth'],states=fn.n_updates,commits=fn.n_commits,build_s=build)
        start=time.perf_counter()
        for batch in [1,4]:
            parts=[];t=time.perf_counter()
            for inputs in x.split(batch):
                if time.perf_counter()-start>180:break
                parts.extend(fn(inputs).tolist())
            elapsed=time.perf_counter()-t
            timings.append(dict(**info,forward_batch=batch,forward_rows=len(parts),seconds=elapsed,
                                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                protocol_sha256=hash_file(lock),status='complete' if len(parts)==8 else 'cost_limit'))
            versions.append(parts)
        for i,(mask,val) in enumerate(zip(masks,versions[0])):
            rows.append(dict(**info,mask=''.join(str(int(b)) for b in mask),removed=int(mask.sum()),
                             observed=versions[0][0],logit=val,effect=versions[0][0]-val,
                             native_factual_error=abs(versions[0][0]-fn.native),
                             serial_batched_discrepancy=abs(val-versions[1][i]) if i<len(versions[1]) else np.nan))
        pd.DataFrame(rows).to_csv(ROOT/f'tables/broad_effects_{split}_{seed}.csv',index=False)
        pd.DataFrame(timings).to_csv(ROOT/f'tables/broad_cost_{split}_{seed}.csv',index=False)
        print(seed,case['query'],fn.n_updates,timings[-2]['seconds'],timings[-1]['seconds'],flush=True)
        assert abs(versions[0][0]-fn.native)<1e-8
        if versions[1]:
            assert np.max(np.abs(np.array(versions[0][:len(versions[1])])-versions[1]))<1e-8


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('split',choices=['register','dev','test']);cli.add_argument('seed',type=int,nargs='?',default=11)
    args=cli.parse_args();torch.set_num_threads(1)
    register() if args.split=='register' else run(args.split,args.seed)
