"""Exact, exhaustive two-event eight-feature games; separate Shapley and Owen targets."""
import argparse
import itertools
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from harness import Calls, ROOT, F3, calc, digest, dump, load_fn, rank, roster
from agop import GEOMETRY, corner_totals, geometry, reconcile
from published import score as author_score
from qualify_published import TableOracle, exact_flat
from subgame import truth as exact_owen

SEEDS = (11,29,47)
TABLES = ROOT/'tables'

def cells(x, reference, query):
    rng = np.random.default_rng([57109, int(query)])
    out = []
    for role, d in enumerate((x-reference).reshape(2,172)):
        order = rank(d)
        rest = order[2:][d[order[2:]] != 0]
        out.extend(172*role + np.r_[order[:2],rng.choice(rest,2,replace=False)])
    return np.asarray(out, dtype=int)

def budgets_check(values, ids):
    for key, scores in values.items():
        assert scores.shape == (8,) and np.isfinite(scores).all(), key
    assert len(np.unique(ids)) == 8

def cached_dev(seed, query, ids, x, ref, events):
    game_path = F3/f'subgames/dev/seed{seed}/q{query}.npz'
    with np.load(game_path) as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        table = archive['coalition_logits']
        values = {name:archive[name] for name in ('gradinput','midpoint','ig16','owen4','v1','ablation')}
    op = TableOracle(x,ref,ids,table)
    op.fn = SimpleNamespace(events=events)
    published, _, _ = author_score(op,x,ref,query)
    values.update({k:v[ids] for k,v in published.items()})
    mid = np.zeros_like(x)
    mid[ids] = values['midpoint']
    gram,_ = geometry(seed)
    values['agop_secant'] = reconcile(mid,x-ref,corner_totals(op,x,ref),gram)[ids]
    with np.load(F3/f'runs/dev/seed{seed}/{query}/base/L2/scores.npz') as z:
        g = z['original_gradient'].reshape(2,172)
    with np.load(GEOMETRY/f'seed{seed}/geometry.npz') as z:
        for name in ('agop','cov','pca'):
            u = z[name+'_basis'][:,:16]
            values[name] = (((g@u)@u.T).ravel()*(x-ref))[ids]
    return values, table

def permutation_oracle_check(table, flat, owen):
    # All 8! orders for flat; block-respecting 2 (4!)^2 orders for Owen.
    perm = np.asarray(list(itertools.permutations(range(8))))
    prefix = np.cumsum(1 << perm, axis=1)
    partial = np.column_stack((np.full(len(perm),table[0]), table[prefix]))
    marginal = np.take_along_axis(np.diff(partial,axis=1),np.argsort(perm,axis=1),axis=1)
    grouped = np.all(perm[:,:4]<4,axis=1) | np.all(perm[:,:4]>=4,axis=1)
    np.testing.assert_allclose(marginal.mean(axis=0),flat,rtol=1e-11,atol=1e-12)
    np.testing.assert_allclose(marginal[grouped].mean(axis=0),owen,rtol=1e-11,atol=1e-12)

def run(split, seed):
    queries = list(roster(split)['query'].iloc[:4])
    for query in queries:
        path = ROOT/f'accuracy/{split}/seed{seed}/q{query}'
        path.mkdir(parents=True,exist_ok=True)
        if (path/'complete.json').is_file():
            continue
        tick = time.perf_counter()
        if split == 'test':
            assert (ROOT/'final_lock.json').is_file()
            fn = load_fn(split,seed,query)
            op = Calls(fn)
            x,reference = fn.x.numpy().ravel(),fn.ref.numpy().ravel()
            events = list(map(int,fn.events))
        else:
            old = F3/f'runs/dev/seed{seed}/{query}/base/L2'
            with np.load(old/'scores.npz') as a:
                x, reference = a['x'], a['reference']
            events = json.loads((old/'lock.json').read_text())['events']
        ids = cells(x,reference,query)
        ref = x.copy()
        ref[ids] = reference[ids]
        fixed = np.delete(np.arange(344),ids)
        if split == 'dev':
            estimates, table = cached_dev(seed,query,ids,x,ref,events)
            count = [0,0,0]
        else:
            all_scores, _, _ = calc(fn,op,x,ref,seed,query,'test',new_method='agop_secant')
            # Raw slopes and coordinate distance have incomparable units to signed game credits.
            estimates = {k:v[ids] for k,v in all_scores.items() if k not in ('gradient','distance')}
            for name in estimates:
                np.testing.assert_allclose(all_scores[name][fixed],0,atol=1e-10)
            count = op.counts().tolist()
        budgets_check(estimates,ids)
        np.savez_compressed(path/'estimated_credits.npz',ids=ids,**estimates)
        dump(path/'score_lock.json',dict(sha256=digest(path/'estimated_credits.npz'),events=events,
              input_cells=ids.tolist(),estimated_seconds=time.perf_counter()-tick,forward_reverse_counts=count,
              ref='observed except eight cells set to prior fitting reference',dev_cache=(split=='dev')))
        if split == 'test':
            states=np.tile(ref,(256,1))
            mask=((np.arange(256)[:,None] >> np.arange(8)) & 1).astype(bool)
            states[:,ids] = np.where(mask,x[ids],ref[ids])
            table = op.val(states)
        flat, owen = exact_flat(table), exact_owen(table)
        permutation_oracle_check(table,flat,owen)
        if split == 'dev':
            with np.load(F3/f'subgames/dev/seed{seed}/q{query}.npz') as a:
                np.testing.assert_allclose(owen,a['exact'],atol=1e-11)
        np.savez_compressed(path/'exact_credits.npz',ids=ids,observed=x[ids],reference=ref[ids],
                            events=np.asarray(events)[ids//172],feature=ids%172,logits=table,shapley=flat,owen=owen)
        dump(path/'complete.json',dict(score_lock=digest(path/'score_lock.json'),
                                      targets=digest(path/'exact_credits.npz'),elapsed_s=time.perf_counter()-tick))
        print(split,seed,query,flush=True)

def summarize():
    records,details,games = [],[],[]
    for split in ('dev','test'):
        for seed in SEEDS:
            for query in roster(split)['query'].iloc[:4]:
                path = ROOT/f'accuracy/{split}/seed{seed}/q{query}'
                assert (path/'complete.json').is_file()
                with np.load(path/'exact_credits.npz') as truth, np.load(path/'estimated_credits.npz') as pred:
                    shapley,owen = truth['shapley'],truth['owen']
                    gap = np.abs(shapley-owen)
                    games.append(dict(split=split,seed=seed,query=query,mean_target_gap=gap.mean(),largest_target_gap=gap.max()))
                    for method in pred.files:
                        if method=='ids': continue
                        est = pred[method]
                        for target in ('shapley','owen'):
                            label = truth[target]
                            err = est-label
                            records.append(dict(split=split,seed=seed,query=query,method=method,target=target,
                               mae=abs(err).mean(),max_error=abs(err).max(),
                               spearman=spearmanr(est,label).statistic,
                               efficiency_gap=est.sum()-(truth['logits'][-1]-truth['logits'][0])))
                            for j in range(8):
                                details.append(dict(split=split,seed=seed,query=query,event=int(truth['events'][j]),
                                  coordinate=int(truth['feature'][j]),method=method,target=target,
                                  estimated=est[j],exact=label[j],signed_error=err[j]))
    records=pd.DataFrame(records)
    records.to_csv(TABLES/'eight_cell_metrics.csv',index=False)
    pd.DataFrame(details).to_csv(TABLES/'eight_cell_credits.csv',index=False)
    pd.DataFrame(games).to_csv(TABLES/'eight_cell_game_differences.csv',index=False)
    summary=records.groupby(['split','target','method'])[['mae','max_error','spearman']].mean()
    summary.to_csv(TABLES/'eight_cell_summary.csv')
    records.groupby(['split','seed','target','method'])[['mae','spearman']].mean().to_csv(TABLES/'eight_cell_seed_summary.csv')
    contrasts=[]
    for (split,target),group in records.groupby(['split','target']):
        wide=group.groupby(['query','method']).mae.mean().unstack()
        draw=np.random.default_rng(58229).integers(len(wide),size=(10000,len(wide)))
        for m in wide:
            d=(wide['agop_secant']-wide[m]).to_numpy()
            lo,hi=np.quantile(d[draw].mean(axis=1),[.025,.975])
            contrasts.append(dict(split=split,target=target,contrast='AGOP secant minus '+m,
                              mae_difference=d.mean(),cluster_ci_low=lo,cluster_ci_high=hi,n_queries=len(wide)))
    pd.DataFrame(contrasts).to_csv(TABLES/'eight_cell_paired.csv',index=False)
    plot_errors(records)

def plot_errors(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame = records.query('split=="test"')
    labels = {'kernelshap':'Flat KernelSHAP','temporal_owen':'TGNNSHAP feature solver',
              'owen4':'Four Owen orders','ig16':'Integrated Gradients (16)',
              'v1':'Isotropic midpoint secant','agop_secant':'AGOP midpoint secant','midpoint':'Midpoint gradient × difference',
              'agop':'AGOP projection (rank 16)'}
    fig, axes = plt.subplots(1,2,figsize=(10,4.2),sharey=True,layout='constrained')
    floor = 1e-7
    for ax,target,title in zip(axes,('shapley','owen'),('Flat Shapley credits','Two-event Owen credits')):
        for i,method in enumerate(labels):
            d = frame.query('target==@target and method==@method').groupby('query').mae.mean()
            ax.scatter(np.maximum(floor,d),[i]*len(d),s=24,facecolors='none',edgecolors='#818b94')
            ax.scatter(max(floor,d.mean()),i,c='#0f6176',marker='D',s=32,zorder=3)
        ax.set_xscale('log'); ax.set_xlim(.6*floor,.05)
        ax.grid(axis='x',alpha=.22); ax.set_axisbelow(True)
        ax.set_title(title); ax.set_xlabel('Mean absolute credit error (logit)')
    axes[0].set_yticks(range(len(labels)),list(labels.values())); axes[0].invert_yaxis()
    fig.suptitle('Exact credit accuracy for four held-out links',fontweight='bold')
    fig.savefig(ROOT/'figures/eight_cell_credit_errors.png',dpi=190)
    plt.close(fig)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('split',choices=['dev','test','summarize'])
    cli.add_argument('seed',type=int,nargs='?',choices=SEEDS)
    args=cli.parse_args()
    if args.split=='summarize':summarize()
    elif args.seed is None:cli.error('seed required for scoring')
    else:run(args.split,args.seed)
