"""Independent full-vector audit of the direction factorial and its statistics."""
from pathlib import Path
import hashlib
import json
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_geometry'
ARMS=('actual','same_history_direction','same_readout_direction','both_same')

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def load(p):return json.loads(p.read_text())

def rate(v):
    if not v:return {'mean':None,'bootstrap_95_interval':None,'context_count':0}
    x=np.asarray(v,dtype=float);rng=np.random.default_rng(20261015)
    return {'mean':float(x.mean()),'bootstrap_95_interval':np.percentile(x[rng.integers(0,len(x),(10000,len(x)))].mean(1),[2.5,97.5]).tolist(),'context_count':len(x)}

def orientation(a,b):return bool(b['qualified'] and a['ep']*b['ep']>0 and a['ec']*b['ec']>0)

def verify(cell,d0,terms,focal,eligible):
    ep=float(terms[focal]) if focal is not None else 0.
    ec=float(terms.sum()-ep);ea=ep+ec
    dp,dc,da=d0+ep,d0+ec,d0+ea
    # Recompute the stored subtraction-based quantities, as in the established definition.
    epp,ecc,eaa=dp-d0,dc-d0,da-d0
    rg=max(abs(epp),abs(ecc))-abs(eaa);tg=max(abs(dp),abs(dc))-abs(da)
    meaningful=epp*ecc<0 and min(abs(epp),abs(ecc))>=.01
    qualified=bool(eligible and meaningful and rg>=.01 and tg>=.01)
    expected=dict(d0=d0,dp=dp,dc=dc,da=da,ep=epp,ec=ecc,ea=eaa,recursive_gain=rg,total_gain=tg,interaction=eaa-epp-ecc)
    for key,value in expected.items():assert abs(cell[key]-value)<=1e-10*max(1,float(np.abs(terms).sum())),key
    assert cell['qualified']==qualified and cell['eligible']==eligible
    assert cell['opposed_meaningful']==meaningful
    assert cell['sign_opposition']==bool(ep*ec<0)
    budget=abs(ep)+abs(ec)
    assert abs(cell['projection_budget']-budget)<=1e-10*max(1,budget)
    normalized=(budget-abs(ea))/budget if budget>1e-12 else 0.
    assert abs(cell['normalized_cancellation']-normalized)<=1e-10
    assert -.000000001<=cell['normalized_cancellation']<=1.000000001


def main():
    lock=load(RESULTS/'tgat_cancellation_geometry_lock.json')
    analysis=load(RESULTS/'tgat_cancellation_geometry_analysis.json')
    assert sha(BASE/'PREREG_TGAT_CANCELLATION_GEOMETRY.md')==lock['protocol_sha256']
    result={'status':'PASS','datasets':{},'script_sha256':sha(__file__)}
    for dataset in ('wikipedia','reddit'):
        for rel,digest in lock['datasets'][dataset]['provenance'].items():assert sha(ROOT/rel)==digest,rel
        with tarfile.open(RESULTS/f'{dataset}_cancellation_geometry_sources.tar.gz') as archive:
            count=0
            for rel,digest in lock['datasets'][dataset]['provenance'].items():
                if Path(rel).suffix not in ('.npy','.csv','.pth'):
                    assert hashlib.sha256(archive.extractfile(rel).read()).hexdigest()==digest
                    count+=1
        plans=load(RESULTS/f'{dataset}_cancellation_channels_plans.json')
        dr={'source_archive_files':count,'splits':{}}
        for split in ('development','replication'):
            path=RESULTS/f'{dataset}_cancellation_geometry_{split}_outcomes.json'
            out=load(path);smoke=load(RESULTS/f'{dataset}_cancellation_geometry_{split}_smoke2.json')
            prior=load(RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_outcomes.json')
            assert len(out['cases'])==100 and smoke['cases']==out['cases'][:2]
            assert out['lock_sha256']==sha(RESULTS/'tgat_cancellation_geometry_lock.json')
            assert path.stat().st_mtime>=(RESULTS/'tgat_cancellation_geometry_lock.json').stat().st_mtime
            assert sha(ROOT/out['vectors_file'])==out['vectors_sha256']
            assert sha(ROOT/smoke['vectors_file'])==smoke['vectors_sha256']
            arrays=np.load(ROOT/out['vectors_file']);small=np.load(ROOT/smoke['vectors_file'])
            w_all,d_all=arrays['weights'],arrays['deltas']
            assert w_all.shape==d_all.shape and w_all.dtype==d_all.dtype==np.float64
            np.testing.assert_array_equal(w_all[:len(small['weights'])],small['weights'])
            np.testing.assert_array_equal(d_all[:len(small['deltas'])],small['deltas'])
            assert np.isfinite(w_all).all() and np.isfinite(d_all).all()
            vector_indices=[];cells_checked=0
            for index,(plan,c) in enumerate(zip(plans[split],out['cases'])):
                assert c['target_event_id']==plan['probe']['target']['event_id']==prior['cases'][index]['target_event_id']
                for context in ('old','new'):
                    assert sorted(c['contexts'][context],key=int)==list(map(str,plan['panel']))
                    for key,row in c['contexts'][context].items():
                        feature=plan['events'][key]
                        pathlist=feature['paths'] if context=='old' else feature['new_paths']
                        assert [(p['name'],p['group'],p['row']) for p in pathlist]==[(p['name'],p['group'],p['row']) for p in row['paths']]
                        focal=next((i for i,p in enumerate(pathlist) if p['name']==feature['focal_name']),None)
                        eligible=len(pathlist)>=2 and focal is not None
                        assert row['physical_eligible']==eligible and row['focal_name']==feature['focal_name']
                        indices=[p['vector_index'] for p in row['paths']];vector_indices+=indices
                        w,d=w_all[indices],d_all[indices]
                        wn,dn=np.linalg.norm(w,axis=1),np.linalg.norm(d,axis=1)
                        verify(row['actual'],row['actual']['d0'],np.sum(w*d,axis=1),focal,eligible)
                        old=prior['cases'][index]['contexts'][context][key]['modes']['fixed_attention']['cells']['7']
                        for name in ('dp','dc','da','d0','ep','ec','ea'):assert abs(row['actual'][name]-old[name])<=1e-5
                        assert row['actual']['qualified']==old['qualified']
                        common={p['name'] for p in feature['new_paths']}
                        candidates=[p for p in feature['paths'] if p['name']!=feature['focal_name'] and p['name'] in common]
                        alternate=min(candidates,key=lambda p:(-p['delta_norm'],p['group'],p['row']))['name'] if candidates else None
                        for scheme,name in dict(focal=feature['focal_name'],alternate=alternate).items():
                            donor=next((i for i,p in enumerate(pathlist) if p['name']==name),None)
                            r=row['donors'][scheme]
                            defined=donor is not None and wn[donor]>1e-12 and dn[donor]>1e-12
                            assert r['donor_name']==name and r['defined']==defined
                            if not defined:
                                assert not r['cells'];continue
                            uw,ud=w[donor]/wn[donor],d[donor]/dn[donor]
                            for arm in ARMS:
                                ww=wn[:,None]*uw if arm in ('same_readout_direction','both_same') else w
                                dd=dn[:,None]*ud if arm in ('same_history_direction','both_same') else d
                                terms=np.sum(ww*dd,axis=1)
                                if arm=='both_same':terms=wn*dn*float(np.dot(uw,ud))
                                verify(r['cells'][arm],row['actual']['d0'],terms,focal,eligible);cells_checked+=1
                                np.testing.assert_allclose(np.linalg.norm(ww,axis=1),wn,atol=1e-12,rtol=1e-10)
                                np.testing.assert_allclose(np.linalg.norm(dd,axis=1),dn,atol=1e-12,rtol=1e-10)
                                if scheme=='focal':assert abs(r['cells'][arm]['ep']-row['actual']['ep'])<=1e-10*max(1,float(abs(terms).sum()))
                                if arm=='both_same':assert not r['cells'][arm]['sign_opposition'] and not r['cells'][arm]['qualified']
                for name,error in c['maximum_errors'].items():
                    bound=1e-6 if name=='unmasked_identity' else (1e-10 if name in ('norm_preservation','focal_invariance','householder_equivalence','sum_interaction') else 1e-5)
                    assert error<=bound,(name,error)
            assert sorted(vector_indices)==list(range(len(w_all)))
            for context in ('old','new'):
                for scheme in ('focal','alternate'):
                    s=analysis['datasets'][dataset][split][context][scheme]
                    physical=[r for c in out['cases'] for r in c['contexts'][context].values() if r['physical_eligible']]
                    undefined=[r for r in physical if not r['donors'][scheme]['defined']]
                    assert s['physical_eligible_events']==len(physical) and s['undefined_direction_events']==len(undefined)
                    assert s['undefined_affine_positive_events']==sum(r['actual']['qualified'] for r in undefined)
                    for arm in ARMS:
                        lists={k:[] for k in ('rate','qualified_retention','oriented_retention','sign_opposition_retention','meaningful_opposition_retention','normalized_cancellation_change','projection_budget_ratio')}
                        counts=dict(qualified_events=0,qualified_queries=0,defined_eligible_events=0,affine_positive_events=0,
                            retained_positive_events=0,oriented_retained_events=0,created_events=0,opposed_but_unqualified_positive_events=0)
                        budgets=[];normalized=[]
                        for case in out['cases']:
                            rows=[r for r in case['contexts'][context].values() if r['physical_eligible'] and r['donors'][scheme]['defined']]
                            pos=[r for r in rows if r['actual']['qualified']]
                            cells=[r['donors'][scheme]['cells'][arm] for r in rows]
                            labels=[c['qualified'] for c in cells]
                            if rows:lists['rate'].append(float(np.mean(labels)))
                            if pos:
                                a=[r['actual'] for r in pos];b=[r['donors'][scheme]['cells'][arm] for r in pos]
                                lists['qualified_retention'].append(float(np.mean([c['qualified'] for c in b])))
                                lists['oriented_retention'].append(float(np.mean([orientation(x,y) for x,y in zip(a,b)])))
                                lists['sign_opposition_retention'].append(float(np.mean([c['sign_opposition'] for c in b])))
                                lists['meaningful_opposition_retention'].append(float(np.mean([c['opposed_meaningful'] for c in b])))
                                lists['normalized_cancellation_change'].append(float(np.mean([y['normalized_cancellation']-x['normalized_cancellation'] for x,y in zip(a,b)])))
                                lists['projection_budget_ratio'].append(float(np.mean([y['projection_budget']/x['projection_budget'] for x,y in zip(a,b)])))
                                budgets += [y['projection_budget']/x['projection_budget'] for x,y in zip(a,b)]
                                normalized += [y['normalized_cancellation'] for y in b]
                                counts['affine_positive_events']+=len(pos)
                                counts['retained_positive_events']+=sum(y['qualified'] for y in b)
                                counts['oriented_retained_events']+=sum(orientation(x,y) for x,y in zip(a,b))
                                counts['opposed_but_unqualified_positive_events']+=sum(y['sign_opposition'] and not y['qualified'] for y in b)
                            counts['qualified_events']+=sum(labels);counts['qualified_queries']+=int(any(labels));counts['defined_eligible_events']+=len(rows)
                            counts['created_events']+=sum(c['qualified'] and not r['actual']['qualified'] for r,c in zip(rows,cells))
                        stored=s['arms'][arm]
                        for key,value in counts.items():assert stored[key]==value,key
                        for key,values in lists.items():
                            expected=rate(values);assert stored[key]['context_count']==expected['context_count']
                            if values:
                                assert abs(stored[key]['mean']-expected['mean'])<=1e-12*max(1,abs(expected['mean']))
                                np.testing.assert_allclose(stored[key]['bootstrap_95_interval'],expected['bootstrap_95_interval'],atol=1e-12,rtol=1e-12)
                        for key,values in dict(projection_budget_ratio_readout_median=budgets,normalized_cancellation_readout_median=normalized).items():
                            assert stored[key]==(float(np.median(values)) if values else None)
                        ori=stored['oriented_retention'];opp=stored['sign_opposition_retention']
                        assert stored['existence_gate']==(counts['qualified_queries']>=10)
                        assert stored['strong_persistence_gate']==bool(ori['context_count']>=30 and ori['mean'] is not None and ori['mean']>=.5 and ori['bootstrap_95_interval'][0]>.3)
                        assert stored['direction_dependence_gate']==bool(opp['mean'] is not None and opp['mean']<=.5 and opp['bootstrap_95_interval'][1]<.7)
                    paired=[]
                    for case in out['cases']:
                        rows=[r for r in case['contexts'][context].values() if r['physical_eligible'] and r['donors'][scheme]['defined'] and r['actual']['qualified']]
                        if rows:paired.append(float(np.mean([int(orientation(r['actual'],r['donors'][scheme]['cells']['same_history_direction']))-int(orientation(r['actual'],r['donors'][scheme]['cells']['same_readout_direction'])) for r in rows])))
                    assert rate(paired)==s['same_history_minus_same_readout_oriented_retention']
            dr['splits'][split]={'raw_direction_cells_audited':cells_checked,'packet_vectors_audited':len(w_all),
                'outcomes_sha256':sha(path),'vectors_sha256':out['vectors_sha256'],'smoke_prefix_exact':True}
        result['datasets'][dataset]=dr
    summaries=[analysis['datasets'][d][s]['old']['focal'] for d in ('wikipedia','reddit') for s in ('development','replication')]
    expected={'heterogeneous_readouts_alone_exist':all(s['arms']['same_history_direction']['existence_gate'] for s in summaries),
        'heterogeneous_histories_alone_exist':all(s['arms']['same_readout_direction']['existence_gate'] for s in summaries),
        'strong_readout_only_persistence':all(s['arms']['same_history_direction']['strong_persistence_gate'] for s in summaries),
        'strong_history_only_persistence':all(s['arms']['same_readout_direction']['strong_persistence_gate'] for s in summaries),
        'history_direction_dependence_under_focal_intervention':all(s['arms']['same_history_direction']['direction_dependence_gate'] for s in summaries),
        'readout_direction_dependence_under_focal_intervention':all(s['arms']['same_readout_direction']['direction_dependence_gate'] for s in summaries),
        'both_uniform_algebraic_sanity':all(s['arms']['both_same']['qualified_events']==0 for s in summaries)}
    assert analysis['replicated_primary_gates']==expected
    prior=load(BASE/'runs/tgat_cancellation_nonlinearity/run_summary.json')
    for rel,digest in prior['artifacts_sha256'].items():assert sha(ROOT/rel)==digest,rel
    result['analysis_sha256']=sha(RESULTS/'tgat_cancellation_geometry_analysis.json')
    (RESULTS/'tgat_cancellation_geometry_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
