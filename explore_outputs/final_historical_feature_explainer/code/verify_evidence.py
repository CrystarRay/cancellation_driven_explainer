"""Rebuild the conference tables from saved interventions, without executing a predictor."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'tables'
METHODS = {'P6':'Reference-local search (P6)', 'P2':'Project P2', 'P4':'Project P4', 'gradient':'Factual gradient','midpoint':'Midpoint gradient','ig':'Integrated Gradients','ablation':'Exact singleton','author8':'Feature Owen (adapted)','wrap_gradient':'Gradient + search','wrap_ig':'IG + search','wrap_ablation':'Singleton + search','wrap_author8':'Feature Owen + search','forward':'Native forward greedy'}
KEY = ['phase','dataset','query','seed','d','k','method']
def read(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def run(source):
    bench=source/'project_p6b_full_sota_benchmark'
    p6=source/'project_p6_retained_state_search'
    frozen=read(p6/'locks/freeze.json')
    for file,digest in frozen['sources'].items():
        assert sha(p6/'source'/file)==digest
    z=pd.read_csv(bench/'tables/settings.csv').set_index(KEY).sort_index()
    groups=[]; masks_checked=0
    for phase in ['main','fresh']:
        for file in sorted((bench/'runs'/phase).glob('*/*/metrics.csv')):
            frame=pd.read_csv(file)
            if frame.empty:continue
            sel=read(file.with_name('selections.json'))
            with np.load(file.with_name('native.npz')) as raw:
                y=float(raw['y']);idx=frame['index'].to_numpy(int)
                err=np.abs(y-raw['keep'][idx]);dr=y-raw['remove'][idx]
                assert err.shape==(len(frame),11)
                cols=raw['cols'];events=raw['events'];assert len(set(cols))==len(cols)
                metrics={'panel':err[:,:3].mean(1),'worst':err[:,:3].max(1),'unseen':err[:,3:].mean(1),'tail':np.sort(err[:,3:],axis=1)[:,-2:].mean(1),'suppression':(1 if y>=0 else -1)*dr[:,:3].mean(1),'absolute':np.abs(dr[:,:3]).mean(1)}
                for row in frame.itertuples():
                    addresses=[(events[cols[j]//172],cols[j]%172) for j in sel[row.tag]]
                    assert len(set(addresses))==len(addresses)==row.k and all(e<row.query for e,_ in addresses)
                masks_checked+=len(frame)
            frame=frame.set_index(KEY);saved=z.loc[frame.index]
            for m,values in metrics.items():
                np.testing.assert_allclose(saved[m],values,atol=1e-12,rtol=1e-12)
                frame[m]=values
            for m in ['worlds','back','verify_worlds','grad_rows','setup_s','verify_s']:
                np.testing.assert_allclose(saved[m],frame[m])
            elapsed=frame.selection_s.copy()
            clocks=file.parent.parent/'clocks.csv'
            if clocks.exists():
                timed=pd.read_csv(clocks).assign(phase=phase).set_index(KEY)
                keys=frame.index.intersection(timed.index)
                elapsed.loc[keys]=timed.loc[keys,'clock_s']
            frame['online_s']=frame.setup_s+elapsed+frame.verify_s
            np.testing.assert_allclose(frame.online_s,saved.online_s)
            frame['total_s']=frame.online_s+saved.build_s+saved.prefix_build_s+saved.reference_build_s
            np.testing.assert_allclose(frame.total_s,saved.total_s)
            groups.append(frame.reset_index())
    allrows=pd.concat(groups,ignore_index=True);assert len(allrows)==len(z) and not allrows.duplicated(KEY).any()
    study=allrows[allrows.phase=='main'];fresh=allrows[allrows.phase=='fresh']
    metrics=['panel','worst','unseen','tail','suppression','absolute','worlds','grad_rows','back','verify_worlds','online_s','total_s']
    def table(data,keys,name):
        v=data.groupby(keys).agg(settings=('panel','size'),links=('query','nunique'),**{m:(m,'mean') for m in metrics}).reset_index()
        v.to_csv(OUT/(name+'.csv'),index=False)
        return v
    totals=table(study,['dataset','method'],'retrospective');table(study,['dataset','method','d'],'by_width')
    table(fresh,['dataset','method'],'prospective')
    base=study[study.method=='P6']
    assert len(base)==512 and base.worlds.eq(18).all() and base.back.eq(1).all() and base.grad_rows.eq(3).all() and base.verify_worlds.eq(22).all()
    for ds,total in [('wiki',384),('reddit',128)]:
        for m in METHODS:assert int(totals[(totals.dataset==ds)&(totals.method==m)].settings.iloc[0])==total
    archived=pd.read_csv(bench/'tables/paired.csv',dtype={'width':str})
    paired=[]
    for ds,block in base.groupby('dataset'):
        key=['query','seed','d','k']
        for m in METHODS:
            if m=='P6':continue
            comp=study[(study.dataset==ds)&(study.method==m)]
            j=block.merge(comp,on=key,suffixes=('_p','_c'),validate='one_to_one')
            for metric in ['panel','unseen','suppression']:
                x=(j[metric+'_p']-j[metric+'_c']).groupby(j['query']).mean().sort_index().values
                rng=np.random.default_rng(6199);boot=rng.choice(x,(12000,len(x))).mean(1)
                lo,hi=np.quantile(boot,[.0125,.9875]);l95,h95=np.quantile(boot,[.025,.975])
                blocks=x.reshape(-1,4).mean(1);bq=np.quantile(rng.choice(blocks,(12000,len(blocks))).mean(1),[.025,.975])
                record=archived.query('dataset==@ds and method==@m and metric==@metric and width=="pooled"').iloc[0]
                np.testing.assert_allclose([x.mean(),lo,hi,l95,h95,*bq],record[['difference','lo975','hi975','lo95','hi95','block_lo','block_hi']].astype(float),atol=1e-12)
                paired.append(dict(dataset=ds,method=m,metric=metric,difference=x.mean(),lo975=lo,hi975=hi,lo95=l95,hi95=h95,block_lo=bq[0],block_hi=bq[1],status=record.status,wins=int((x<0 if metric!='suppression' else x>0).sum())))
    pd.DataFrame(paired).to_csv(OUT/'paired_checks.csv',index=False)
    prune=pd.read_csv(p6/'tables/prune.csv')
    prune.groupby(['dataset','method'])[['panel','unseen','suppression','worlds']].mean().to_csv(OUT/'pruning.csv')
    assert not set(zip(prune.dataset,prune['query']))&set(zip(base.dataset,base['query']))
    summary=totals.set_index(['dataset','method'])
    lines=[]
    for m,label in METHODS.items():
        w=summary.loc['wiki',m];r=summary.loc['reddit',m]
        lines.append(label+' & '+' & '.join([f'{w.panel:.5f}',f'{r.panel:.5f}',f'{w.unseen:.5f}',f'{r.unseen:.5f}',f'{w.worlds:,.0f}',f'{r.worlds:,.0f}'])+r' \\')
    (OUT/'main_rows.tex').write_text('\n'.join(lines)+'\n')
    print(f'Verified {masks_checked} method settings, {len(base)} retrospective P6 settings, {len(paired)} paired comparisons.')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,default=ROOT.parent,help='Directory containing the two archived project directories');run(a.parse_args().source)
