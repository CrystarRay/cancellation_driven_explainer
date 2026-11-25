"""Independent full-state historical replacement, compact-oracle audit, and deep-tail stresses."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT.parent
sys.path.insert(0, str(EXP/'long_range_feature_attribution_h0/source'))
from independent_native import commit, score
from independent_path import Dataset, model, empty, replay_step, parameter_hash


def full_logit(net, groups, prefix, batch, query, events, value, slow=False):
    """Record wall time for complete donor-to-query replay, including all historical events."""
    tic = time.perf_counter()
    mem, last, start = prefix
    ids = torch.tensor(events, dtype=torch.long)
    old = net.edge_raw_features[ids].clone()
    assert net.edge_raw_features.data_ptr() == net.embedding_module.edge_features.data_ptr()
    try:
        net.edge_raw_features[ids] = value.reshape(len(ids), 172)
        if slow:
            net.memory.memory.copy_(mem)
            net.memory.last_update.copy_(last)
            for group in groups[start:batch]:
                commit(net, group)
            current = net.memory.memory
        else:
            for group in groups[start:batch]:
                mem, last = replay_step(net, mem, last, group)
            current = mem
        y = score(net, current, query)
    finally:
        net.edge_raw_features[ids] = old
    return y, time.perf_counter() - tic


def test_allowed(split):
    if split == 'test' and not (ROOT/'locks/confirmation.json').exists() and not (ROOT/'locks/release.json').exists():
        raise RuntimeError('Confirmation requires the lead release lock')


def run(split, seed, mode):
    test_allowed(split)
    start = time.perf_counter()
    queries = pd.read_csv(ROOT/'tables/queries.csv')
    q = queries[queries.split==split].sort_values('batch').iloc[0].to_dict()
    data = Dataset()
    groups = data.train_batches + data.val_batches + data.batches(data.test)
    net, ck = model(data, seed, 1985, 'cpu')
    net.set_neighbor_finder(data.finder(pd.concat([data.train, data.val, data.test])))
    assert ck['precision'] == 'repaired-mask full-float64' and all(not p.requires_grad for p in net.parameters())
    with np.load(EXP/'historical_feature_explainer_fex1'/f'seed{seed}/geometry.npz') as z:
        fitref = torch.from_numpy(z['reference'].copy())
    if mode == 'extreme':
        roster = pd.read_csv(ROOT/'tables/extreme_feasibility.csv')
        roster = roster[roster['query']==q['query']].sort_values('reason')
    else:
        roster = pd.read_csv(ROOT/'tables/donors.csv')
        roster = roster[roster['query']==q['query']].sort_values('ordinal')
    ids = roster.event.astype(int).tolist()
    x = net.edge_raw_features[ids].detach().clone().flatten()
    ref = fitref.repeat(len(ids))
    batch, first = int(q['batch']), int(roster.event_batch.min())
    mem,last = empty(net)
    with torch.no_grad():
        for g in groups[:first]:
            mem,last = replay_step(net,mem,last,g)
    prefix=(mem,last,first)
    output={}
    rows=[]
    if mode == 'extreme':
        assert len(ids) == 2
        vals = {'observed':x, 'earliest':torch.cat((fitref,x[172:])), 'max_min_depth':torch.cat((x[:172],fitref)), 'both':ref}
    else:
        from native_h1 import get_context
        h=1e-5
        fn = get_context(seed,int(q['query']),tuple(ids))
        assert torch.equal(fn.x, x) and torch.equal(fn.ref, ref)
        rng=np.random.default_rng([711965,int(q['query'])])
        u=torch.from_numpy(rng.standard_normal(x.numel()));u/=u.norm()
        leaf=x.clone().requires_grad_(True)
        grad=torch.autograd.grad(fn(leaf[None]).sum(),leaf)[0]
        direction=float(torch.dot(grad,u))
        vals={'observed':x,'reference':ref,'midpoint':(x+ref)/2,'positive':x+h*u,'negative':x-h*u}
        # Four donors are involved; compare the original mutable aggregator at one nontrivial state.
    for label, value in vals.items():
        with torch.no_grad():
            y, seconds = full_logit(net,groups,prefix,batch,q,ids,value,slow=(mode=='panel' and label=='midpoint'))
            expected = float(fn(value[None])[0]) if mode=='panel' else np.nan
        output[label]=y
        rows.append(dict(query=q['query'],seed=seed,split=split,mode=mode,case=label,events=json.dumps(ids),
                         native=y,compact=expected,compact_error=abs(y-expected),seconds=seconds,
                         first_batch=first,commits=batch-first,stateful_native=int(mode=='panel' and label=='midpoint')))
    meta=dict(seed=seed,query=q['query'],split=split,mode=mode,checkpoint=ck['sha256'],parameter_hash=ck['parameter_hash'])
    if mode=='extreme':
        meta.update(single_earliest=output['observed']-output['earliest'],single_max_min=output['observed']-output['max_min_depth'],
                    joint=output['observed']-output['both'],I=output['observed']-output['earliest']-output['max_min_depth']+output['both'])
    else:
        meta.update(max_logit_error=max(r['compact_error'] for r in rows),analytical=direction,
                    central=(output['positive']-output['negative'])/(2*h))
        meta['fd_error']=abs(meta['central']-direction)
        meta['qualified']=meta['fd_error'] < 2e-5 and meta['max_logit_error'] < 1e-8
    assert torch.equal(net.edge_raw_features[ids].flatten(),x) and ck['parameter_hash']==parameter_hash(net)
    meta.update(total_seconds=time.perf_counter()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    out=ROOT/'audit'/f'{mode}_{split}_{seed}'
    pd.DataFrame(rows).to_csv(out.with_suffix('.csv'),index=False)
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta), flush=True)
    if mode=='panel':
        assert meta['qualified']


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('split', choices=['dev','test'])
    cli.add_argument('seed',type=int)
    cli.add_argument('mode',choices=['extreme','panel'])
    args=cli.parse_args()
    torch.set_num_threads(1)
    run(args.split,args.seed,args.mode)
