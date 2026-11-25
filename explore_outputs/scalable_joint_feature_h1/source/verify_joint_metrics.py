"""Recompute joint errors, observed pair signs and population-level address-overlap sensitivity."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
METHODS=('observed','midpoint','singletons','ig','agop','owen','kernelshap')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def callkey(mask, addresses, active):
    return tuple(sorted((int(e),int(j)) for i,(e,j) in enumerate(addresses)
                        if (mask>>i)&1 and active[i]))


def summarize(detail):
    summary=[]
    for key, grp in detail.groupby(['method','seed','query','cohort']):
        all_y=grp.y.to_numpy()
        errors=np.abs(grp.error.to_numpy())
        effect_scale=abs(all_y).sum()
        if np.all(all_y == all_y[0]) or grp.predicted.nunique()<2:
            rho=np.nan
        else:
            rho=float(spearmanr(all_y,grp.predicted).statistic)
        summary.append(dict(zip(('method','seed','query','cohort'),key))|dict(n=len(grp),mae=errors.mean(),
                       relative_l1=errors.sum()/max(1e-6*len(grp),effect_scale),signed_rho=rho,
                       material=int((abs(all_y)>1e-6).sum()),true_l1=effect_scale))
    return pd.DataFrame(summary)


def run(split):
    panels=json.loads((ROOT/'locks/panels.json').read_text())
    panels=[p for p in panels if p['split']==split]
    seeds=[11] if split=='dev' else [11,29,47]
    barrier=json.loads((ROOT/'locks'/f'{split}_seals.json').read_text())
    tables=[]; checks=[]
    for seed in seeds:
        byquery=defaultdict(set)
        games=[]
        # Flatten each physically identical removal to its sorted, changing (event, original column) set.
        for p in panels:
            q=p['query']; name=p['panel']
            dest=ROOT/'runs'/split/str(q)/f'seed{seed}'/name
            sf=dest/'seal.json'; assert digest(sf)==barrier[str(sf.relative_to(ROOT))]
            for f,h in json.loads(sf.read_text())['hashes'].items(): assert digest(dest/f)==h
            addresses=[(p['events'][j//172],j%172) for j in p['columns']]
            a=np.load(dest/'predictions.npz')
            active=(a['x']!=a['ref']).tolist()
            visits=json.loads((dest/'calibration_masks.json').read_text())
            touched={callkey(i,addresses,active) for v in visits.values() for i in v}
            byquery[q].update(touched)
            games.append((p,dest,addresses,active,touched))
        for p,dest,addresses,active,touched in games:
            q=p['query'];name=p['panel']
            a=np.load(dest/'predictions.npz'); z=np.load(dest/'exact.npz')
            y=float(z['factual']) - z['logits']
            assert np.allclose(y,z['effects'],rtol=0,atol=1e-14)
            assert np.max(abs(z['serial_logits']-z['logits']))<1e-8
            assert np.max(abs(z['verified_logits']-z['logits'][z['verified_indices']]))<1e-8
            seen_other=0; seen=0; unique=set(); sizes=[]; nse=[]
            for j,gr in enumerate(p['groups']):
                mask=int(gr['mask'])
                assert mask==z['ids'][j]==a['ids'][j]
                key=callkey(mask,addresses,active); unique.add(key)
                panelnew=key not in touched
                globalnew=key not in byquery[q]
                assert panelnew==a['novel'][j]
                seen+=int(not panelnew);seen_other+=int(panelnew and not globalnew)
                cells=[c for c in range(len(active)) if (mask>>c)&1]
                s=a['singletons_credit'][cells]
                for m in METHODS:
                    pred=float(a[m+'_credit'][cells].sum())
                    assert abs(pred-a[m][j])<1e-12
                    # Rank the frozen predictor's saved group values; changing addition order can break tiny ties.
                    pred=float(a[m][j])
                    if panelnew:
                        row=dict(seed=seed,method=m,query=q,panel=name,k=gr['size'],scope=gr['scope'],
                              predicted=pred,y=y[j],error=pred-y[j],singleton_abs=float(abs(s).sum()),singleton_sum=s.sum(),
                              true_pair_I=float(s.sum()-y[j]) if len(cells)==2 else np.nan)
                        tables.append(row|dict(cohort='panel_unseen'))
                        if globalnew:tables.append(row|dict(cohort='global_unseen'))
            checks.append(dict(seed=seed,query=q,panel=name,prescribed=len(y),distinct_effective_groups=len(unique),
                               seen_inside_panel=seen,seen_elsewhere_only=seen_other,global_unseen=len(y)-seen-seen_other))
    pd.DataFrame(checks).to_csv(ROOT/'audit'/f'{split}_mask_overlap.csv',index=False)
    all_rows=pd.DataFrame(tables)
    panel_only=all_rows[all_rows.cohort=='panel_unseen']
    pairs=panel_only[panel_only.k==2]
    actual_path=ROOT/'tables'/f'{split}_interaction.csv'
    if actual_path.exists():
        target=pd.read_csv(actual_path).set_index(['query','seed','method'])
        for (q,seed,m),v in pairs.groupby(['query','seed','method']):
            actual=v.true_pair_I.to_numpy()
            material=abs(actual)>np.maximum(1e-6,.1*np.maximum(abs(v.y),v.singleton_abs))
            pred=v.singleton_sum.to_numpy()-v.predicted.to_numpy()
            row=target.loc[q,seed,m]
            assert int(row.material)==int(material.sum()) and int(row.n)==len(v)
            assert abs(row.interaction_mae-abs(actual-pred).mean())<1e-12
            if material.any():
                assert abs((np.sign(pred[material])==np.sign(actual[material])).mean()-row.material_sign)<1e-12
    df=summarize(all_rows)
    df.to_csv(ROOT/'audit'/f'{split}_query_joint_metrics.csv',index=False)
    out=[]
    for (m,coh),g in df.groupby(['method','cohort']):
        for metric in ('mae','relative_l1','signed_rho'):
            by_query=g.groupby('query')[metric].mean().dropna()
            if not len(by_query):continue
            rng=np.random.default_rng(60219)
            vals=by_query.to_numpy()
            sample=vals[rng.integers(len(vals),size=(5000,len(vals)))].mean(axis=1)
            lo,hi=np.quantile(sample,[.025,.975])
            out.append(dict(method=m,cohort=coh,metric=metric,estimate=vals.mean(),lower=lo,upper=hi,queries=len(vals)))
    pd.DataFrame(out).to_csv(ROOT/'audit'/f'{split}_cluster_metrics.csv',index=False)
    main = ROOT/'tables'/f'{split}_summary.csv'
    if main.exists():
        target = pd.read_csv(main).set_index(['method','metric'])
        for r in out:
            if r['cohort'] != 'panel_unseen':continue
            t = target.loc[r['method'], 'relative_mae' if r['metric']=='relative_l1' else r['metric']]
            assert np.allclose([r['estimate'], r['lower'], r['upper']],t[['mean','lower','upper']].to_numpy(float),
                               rtol=1e-9,atol=1e-12),(r,t)
    pair_path=ROOT/'tables'/f'{split}_paired.csv'
    if pair_path.exists():
        result=pd.read_csv(pair_path).set_index(['method','metric'])
        local=df[df.cohort=='panel_unseen']
        for item,metric in [('mae','mae'),('relative_l1','relative_mae'),('signed_rho','signed_rho')]:
            wide=local.pivot(index=['query','seed'],columns='method',values=item)
            for m in METHODS:
                values=(wide[m]-wide.singletons).groupby('query').mean().dropna().to_numpy()
                if not len(values):continue
                draws=np.random.default_rng(60219).choice(values,(5000,len(values))).mean(axis=1)
                expected=[values.mean(),*np.quantile(draws,[.025,.975])]
                assert np.allclose(result.loc[(m,metric),['mean','lower','upper']].to_numpy(float),expected,
                                   rtol=1e-9,atol=1e-12)
    print(split, len(checks), 'query/seed/panel games; visible calibration requests in another panel',sum(r['seen_elsewhere_only'] for r in checks))


if __name__=='__main__':
    import sys
    run(sys.argv[1])
