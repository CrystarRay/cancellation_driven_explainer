from enroll import *
from pathlib import Path
import platform,subprocess,importlib.metadata
def audit():
    release=EXP/'project_p6_retained_state_search';frozen=json.loads((release/'locks/freeze.json').read_text())['sources']
    for file,dig in frozen.items():assert sha(release/'source'/file)==dig
    observed={};assets=[]
    for ds in ('wiki','reddit','uci'):
        df,x,_=load(ds);df=df.set_index('e_idx',drop=False);train,val,test=parts(df);coh=json.loads((ROOT/f'configs/{ds}_cohort.json').read_text())
        old,_=previous(ds)
        old.update(int(v['query']) for v in json.loads((EXP/'project_p2_multibranch/locks/queries.json').read_text()) if v['dataset']==ds)
        assert not old&{r['query'] for r in coh}
        assert len(set(r['query'] for r in coh))==28
        assert len(set((r['source'],r['destination']) for r in coh))==28
        dist=[];seen=[];over=[];coords=[];nshared=[];tests=[r for r in coh if r['split']=='test']
        fitrows=np.unique(np.concatenate([r['fit_ids'] for r in coh]))
        means=[x[r['fit_ids']].mean(0,dtype=float) for r in coh]
        for r in coh:
            assert r['query'] in (test.index if r['split']=='test' else val.index)
            assert df.loc[r['events'],'ts'].max()<r['time']
            assert set(r['withheld']+r['fit_ids']+r['fit'])<=set(train.index)
            previous_cols=set()
            for d,cols in r['pools'].items():
                assert previous_cols<=set(cols) and len(set(cols))==int(d);previous_cols=set(cols)
                idx=np.unique(np.asarray(cols)%x.shape[1]);valkey=lambda a:np.asarray(a,dtype='<f8')[idx].tobytes()
                bank={valkey(x[i]) for i in fitrows}|{valkey(a) for a in means}
                held={valkey(x[i]) for i in r['withheld']};assert len(held)==8 and not held&bank
                if r['split']=='test':dist.append(dict(dataset=ds,query=r['query'],d=int(d),rms_displacement=float(np.sqrt(np.mean((x[r['withheld']][:,idx]-means[coh.index(r)][idx])**2)))))
        for i,r in enumerate(tests):
            for s in tests[:i]:nshared.append(len(set(r['events'])&set(s['events'])))
        observed[ds]=dict(fresh_ids=True,changed_panel_values_disjoint=True,links=len(tests),overlapping_candidate_event_pairs=int(np.count_nonzero(nshared)),pairs=len(nshared),max_shared=max(nshared),reference_distances=dist)
        for path in ([ROOT/'assets/CollegeMsg.txt.gz',ROOT/'assets/uci.csv',ROOT/'assets/uci.npy'] if ds=='uci' else [DATA/f"ml_{'wikipedia' if ds=='wiki' else ds}{s}" for s in ['.csv','.npy','_node.npy']]):
            assets.append(dict(path=str(path),sha=sha(path),bytes=path.stat().st_size))
    dump(ROOT/'configs/input_hashes.json',assets);dump(ROOT/'tables/enrollment_audit.json',observed)
    dump(ROOT/'configs/environment.json',dict(python=platform.python_version(),platform=platform.platform(),packages={'shap':__import__('benchmark').pub.shap.__version__,**{s:importlib.metadata.version(s) for s in ['torch','pandas','numpy','matplotlib','scipy','scikit-learn']}},repo=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),frozen_selector=frozen,prior_archive_sha256=sha(EXP/'final_historical_feature_explainer/reproducibility/evidence.tar.gz')))
if __name__=='__main__':audit()
