"""Independent selection, signed credit, and native-logit arithmetic audit."""
from pathlib import Path
import argparse,hashlib,json,itertools,math
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
F3=ROOT.parent/'autonomous_tgn_feature_explainer_fex3'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def scores_and_effects(split):
    tab=pd.read_csv(ROOT/'cohort.csv').query('split==@split')
    records=[]
    first_measure=[];locktimes=[]
    for seed in (11,29,47):
        baseline=np.load(ROOT.parent/f'tgn_feature_discovery_fex2/raw/seed{seed}/geometry.npz')
        for row in tab.itertuples():
            folder=ROOT/'runs'/split/f'seed{seed}'/str(row.query)
            seal=read(folder/'lock.json');locktimes.append((folder/'lock.json').stat().st_mtime_ns)
            assert sha(folder/'scores.npz')==seal['scores']
            assert sha(folder/'selections.json')==seal['selections']
            events=(row.source_message,row.destination_message)
            assert tuple(seal['events'])==events
            selection=read(folder/'selections.json');feat=np.load(folder/'scores.npz')
            valid={}
            for s in selection:
                state,method,k=s['state'],s['method'],s['k']
                assert k in (4,8,16,32)
                values=feat[state+'_'+method]
                assert values.shape==(344,) and np.isfinite(values).all()
                order=sorted(range(344),key=lambda j:(-abs(values[j]),j))
                assert order[:k]==s['indices']
                assert s['features']==[[int(events[j//172]),j%172] for j in order[:k]]
                valid[state,method,k]=order[:k]
            group=pd.read_csv(folder/'fidelity.csv')
            first_measure.append((folder/'fidelity.csv').stat().st_mtime_ns)
            assert len(group)==len([k for k in valid if k[0]=='original'])
            assert not group.duplicated(['method','k']).any()
            assert len(set(zip(group.method,group.k)))==len(group)
            assert np.allclose(group.signed,group.original-group.removed,atol=1e-12)
            assert np.allclose(group.comp,abs(group.signed),atol=1e-12)
            assert np.allclose(group.suff,abs(group.retained-group.original),atol=1e-12)
            d=feat['x']-feat['ref'];assert np.allclose(feat['ref'],np.tile(baseline['reference'],2))
            obs=read(folder/'observations.json')
            assert np.max(abs(group.original-obs[0]['original']))<1e-9
            for rr in group.itertuples():
                ids=valid['original',rr.method,rr.k]
                assert abs(np.linalg.norm(d[ids])-rr.drop_norm)<1e-9
            errs=[]
            if split=='test':
                from_agop,from_cov,from_pca=[baseline[m+'_basis'][:,:16] for m in ('agop','cov','pca')]
                g=feat['original_gradient'].reshape(2,-1)
                for m,U in zip(('agop','cov','pca'),(from_agop,from_cov,from_pca)):
                    errs.append(np.max(abs(((g@U)@U.T).ravel()*d-feat['original_'+m])))
                assert np.allclose(feat['original_gradinput'],g.ravel()*d)
                assert max(errs)<1e-9
                original=pd.read_csv(ROOT/f'contexts/seed{seed}/checks.csv').set_index('query').loc[row.query,'native']
            else:
                original=pd.read_csv(F3/f'contexts/seed{seed}/dev_checks.csv').query('level==2').set_index('query').loc[row.query,'logit']
            native_err=float(max(abs(group.original-original)))
            assert native_err<1e-8
            st=folder/'stability.csv'
            if st.exists():
                for rr in pd.read_csv(st).itertuples():
                    orig=set(valid['original',rr.method,rr.k]);new=set(valid[rr.state,rr.method,rr.k])
                    assert abs(rr.jaccard-len(orig&new)/len(orig|new))<1e-12
                    if rr.state=='reordered':assert abs(rr.logit_change)<1e-9
            records.append(dict(seed=seed,query=row.query,n_methods=group.method.nunique(),selection_rows=len(valid),forward_group_rows=len(group),original_max_abs_native_error=native_err,three_projection_max_abs_error=max(errs or [0.])))
    assert max(locktimes)<=min(first_measure),'Split-wide selection lock must precede first group evaluation.'
    df=pd.DataFrame(records)
    df.to_csv(ROOT/'audit'/f'{split}_scores.csv',index=False)
    return df
def paired():
    frames=[]
    for p in (ROOT/'runs/test').glob('seed*/*/fidelity.csv'):
        frames.append(pd.read_csv(p).assign(seed=int(p.parent.parent.name[4:]),query=int(p.parent.name)))
    f=pd.concat(frames,ignore_index=True)
    piv=f.pivot(index=['query','seed','k'],columns='method',values=['comp','suff','matched'])
    rows=[];rng=np.random.default_rng(9267)
    sel=['agop']
    if 'agop_secant' in f.method.unique():sel.append('agop_secant')
    for m in sel:
        for metric,sgn in [('comp',1),('suff',-1),('matched',1)]:
            for other in f.method.unique():
                d=(sgn*(piv[metric][m]-piv[metric][other])).groupby('query').mean()
                z=np.mean(rng.choice(d.to_numpy(),(5000,len(d))),axis=1)
                rows.append(dict(candidate=m,comparator=other,metric=metric,n_queries=len(d),mean=d.mean(),ci_low=np.quantile(z,.025),ci_high=np.quantile(z,.975)))
    pd.DataFrame(rows).to_csv(ROOT/'audit/independent_paired.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['dev','test']);a=p.parse_args()
    z=scores_and_effects(a.phase);print(z.groupby('seed').agg({'n_methods':'max','selection_rows':'sum','forward_group_rows':'sum','original_max_abs_native_error':'max','three_projection_max_abs_error':'max'}))
    if a.phase=='test':paired()
