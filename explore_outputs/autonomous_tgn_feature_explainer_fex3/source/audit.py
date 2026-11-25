"""Independent FEX3 audit using stored artifacts and original dataset rows only."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT.parent
FEX1=EXP/'historical_feature_explainer_fex1'
FEX2=EXP/'tgn_feature_discovery_fex2'
OUT=ROOT/'audit'
SEEDS=(11,29,47)

def read(path):
    return json.loads(path.read_text())

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def write(path, obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda v:v.item())+'\n')

def prior():
    OUT.mkdir(exist_ok=True)
    d=pd.read_csv(FEX2/'raw/results.csv')
    d['abs_residual']=abs(d.signed-d.sum_single_signed)
    assert np.allclose(d.abs_residual,abs(d.nonadditivity))
    d['opposing_signs']=np.sign(d.signed)*np.sign(d.sum_single_signed)<0
    cols=['comp','suff','abs_residual','opposing_signs']
    d.groupby(['method','k'])[cols].mean().to_csv(OUT/'prior_diagnostic_by_budget.csv')
    d.groupby('method')[cols].mean().to_csv(OUT/'prior_diagnostic_pooled.csv')
    provenance=read(FEX1/'provenance.json')
    checks=[]
    for path,value in provenance['data'].items():
        found=sha(Path(path))
        assert found==value
        checks.append(dict(asset=path,hash=found))
    for rec in provenance['checkpoints']:
        path=Path(rec['path'])
        assert rec['seed'] in SEEDS and rec['stage']=='Final' and rec['step']==1985
        assert rec['precision']=='repaired-mask full-float64'
        found=sha(path)
        assert found==rec['sha256']
        checks.append(dict(asset=str(path),hash=found))
    pd.DataFrame(checks).to_csv(OUT/'frozen_inputs.csv',index=False)

def prior_registries():
    paths=[Path(row['path']) for row in read(EXP/'gradient_selection_v1/EXCLUSION_SOURCES.json')]
    paths.extend([EXP/'gate_conditioned_geometry_r0'/suffix/'observations.csv' for suffix in ('seed11','pilot')])
    paths.extend([EXP/p for p in ('agop_weight_geometry_r0/COHORT.csv','gradient_selection_v1/cohort.csv','tgn_feature_explainer_fex0/cohort.csv','historical_feature_explainer_fex1/cohort.csv','tgn_feature_discovery_fex2/cohort.csv')])
    return paths

def timeline_inputs():
    """Reconstruct native training omissions and query history from the raw chronological CSV."""
    import random
    provenance=read(FEX1/'provenance.json')
    events_path=next(Path(p) for p in provenance['data'] if p.endswith('events.csv'))
    x=np.load(events_path.parent/'edge_features.npy',mmap_mode='r')
    events=pd.read_csv(events_path)
    lo,hi=np.quantile(events.ts,[.7,.85])
    nodes=set(events.u)|set(events.i)
    pool=sorted(set(events.loc[events.ts>lo,'u'])|set(events.loc[events.ts>lo,'i']))
    held=set(random.Random(2020).sample(pool,int(.1*len(nodes))))
    train=events.loc[(events.ts<=lo)&~events.u.isin(held)&~events.i.isin(held)]
    val=events.loc[(events.ts>lo)&(events.ts<=hi)]
    test=events.loc[events.ts>hi]
    visible=pd.concat([train,val,test])
    history={}
    for edge in visible.itertuples(index=False):
        history.setdefault(edge.u,[]).append((edge.ts,edge.idx,edge.i))
        history.setdefault(edge.i,[]).append((edge.ts,edge.idx,edge.u))
    return events,train,val,test,history,x

def tree(history,nodes,times,depth=2):
    """Explicit latest ten strict-time lookups, including recursive repeated occurrences."""
    if depth==0:return []
    slots=[]
    for node,t in zip(nodes,times):
        for when,edge,neighbor in [r for r in history.get(node,[]) if r[0]<t][-10:]:
            slots.append(int(edge))
            slots.extend(tree(history,[neighbor],[when],depth-1))
    return slots

def inspect_cohort(c,source_donor,destination_donor):
    from collections import Counter
    OUT.mkdir(exist_ok=True)
    events,train,val,test,history,x=timeline_inputs()
    refdf=pd.read_csv(FEX1/'cohort.csv').query('split=="fit"')
    ref=x[refdf.event.values].mean(axis=0)
    assert all(np.array_equal(ref,np.load(FEX1/f'seed{s}/geometry.npz')['reference']) for s in SEEDS)
    assert len(c)==20 and c['query'].is_unique and c.batch.is_unique
    assert not c.duplicated(['source','destination']).any()
    assert (c[source_donor]!=c[destination_donor]).all()
    events_and_queries=set(c['query'])|set(c[source_donor])|set(c[destination_donor])
    assert len(events_and_queries)==3*len(c)
    pairs=set(zip(c.source,c.destination))
    for p in prior_registries():
        old=pd.read_csv(p)
        if 'dataset' in old:old=old[old.dataset=='wikipedia']
        assert not pairs.intersection(zip(old.source,old.destination)),p
        for col in ['edge','query','event_id','anchor_edge','event','source_message','destination_message','raw_event','update_edge']:
            if col in old:assert not events_and_queries.intersection(pd.to_numeric(old[col],errors='coerce').dropna()),(p,col)
    report=[]
    for row in c.to_dict('records'):
        is_dev=row['split'] in ('dev','development')
        group,offset=(val, int(np.ceil(len(train)/200))) if is_dev else (test,int(np.ceil(len(train)/200)+np.ceil(len(val)/200)))
        loc=np.flatnonzero(group.idx==row['query']).item()
        assert row['batch']==offset+loc//200
        first=(loc//200)*200
        assert first>=200
        prev=group.iloc[first-200:first]
        target=group.iloc[loc]
        assert (row['source'],row['destination'],row['time'])==(target.u,target.i,target.ts) and target.ts>prev.ts.max()
        counts=Counter(tree(history,[target.u,target.i],[target.ts,target.ts]))
        for role,col,node,donor in [('source','u',target.u,source_donor),('destination','i',target.i,destination_donor)]:
            eid=row[donor];native=prev[prev[col]==node].iloc[-1]
            assert native.idx==eid
            recipients=[]
            for col2,other in [('u',native.u),('i',native.i)]:
                if prev[prev[col2]==other].iloc[-1].idx==eid:recipients.append(int(other))
            report.append(dict(split=row['split'],query=target.idx,role=role,event=eid,event_time=native.ts,query_time=target.ts,source=native.u,destination=native.i,n_selected_recipients=len(recipients),recipients=json.dumps(recipients),direct_slots=counts[eid],exact_feature_value_in_fit=bool(np.any(np.all(x[refdf.event.values]==x[int(eid)],axis=1)))))
    pd.DataFrame(report).to_csv(OUT/'independent_event_provenance.csv',index=False)
    return pd.DataFrame(report)


def slots(history,nodes,times):
    event=np.zeros((len(nodes),10),int)
    dest=np.zeros_like(event)
    stamp=np.zeros_like(event,dtype=float)
    for row,(node,t) in enumerate(zip(nodes,times)):
        for j,(ct,e,n) in enumerate([r for r in history.get(node,[]) if r[0]<t][-10:]):
            event[row,j],dest[row,j],stamp[row,j]=e,n,ct
    return event,dest,stamp

def check_contexts(split):
    tab=pd.read_csv(ROOT/'cohort.csv')
    seal=read(ROOT/'cohort_lock.json')
    assert sha(ROOT/'cohort.csv')==seal['sha256']
    for p,hashval in seal['prior_tables'].items():assert sha(Path(p))==hashval
    registered=inspect_cohort(tab,'source_message','destination_message')
    roster=tab.loc[tab.split==split]
    *_,history,x=timeline_inputs()
    provenance=read(FEX1/'provenance.json')
    result=[]
    for seed in SEEDS:
        ck=next(rec for rec in provenance['checkpoints'] if rec['seed']==seed)
        folder=ROOT/'contexts'/f'seed{seed}'
        seal=read(folder/f'{split}_qualification.json')
        assert seal['checkpoint']==ck['sha256'] and seal['weight_hash']==ck['parameter_hash']
        p=folder/f'{split}_checks.csv'
        assert sha(p)==seal['checks_hash'] and seal['cohort']==sha(ROOT/'cohort.csv')
        q=pd.read_csv(p)
        assert q[['query','level']].drop_duplicates().shape[0]==len(q)==2*len(roster)
        assert set(q['query'])==set(roster['query']) and set(q.level)=={1,2}
        assert np.isfinite(q[['logit','forward_error','reference_error','fd_error','gradient_add_error','memory_gradient_norm','direct_gradient_norm']]).all().all()
        assert q.forward_error.max()<1e-8 and q.reference_error.max()<1e-8 and q.fd_error.max()<1e-5 and q.gradient_add_error.max()<1e-9
        for r in roster.to_dict('records'):
            rows=registered[registered['query']==r['query']]
            with np.load(folder/f"q{r['query']}.npz") as a:
                events=rows.event.values
                assert np.array_equal(events,a['events'])
                nodes=np.array([r['source'],r['destination']]);times=np.full(2,r['time'])
                assert np.array_equal(a['nodes2'],nodes) and np.array_equal(a['times2'],times)
                for layer in (2,1):
                    edge,nbr,ts=slots(history,nodes,times)
                    assert np.array_equal(a[f'edges{layer}'],edge)
                    nodes=nbr.flatten();times=ts.flatten()
                    assert np.array_equal(a[f'nodes{layer-1}'],nodes) and np.array_equal(a[f'times{layer-1}'],times)
                for i,rr in enumerate(rows.itertuples(index=False)):
                    assert list(a['recipient'][a['recipient_event_index']==i])==json.loads(rr.recipients)
                assert len(np.unique(a['recipient']))==len(a['recipient'])
                for level in (1,2):
                    val=q[(q['query']==r['query'])&(q.level==level)].iloc[0]
                    assert json.loads(val.direct_slots)==rows.direct_slots.tolist()[:level]
                    assert json.loads(val.recipients)==a['recipient'][a['recipient_event_index']<level].tolist()
        result.append(dict(seed=seed,split=split,queries=len(roster),level_contexts=len(q),native_forward_abs_max=q.forward_error.max(),native_reference_abs_max=q.reference_error.max(),directional_derivative_abs_max=q.fd_error.max(),memory_context_gradient_additivity_abs_max=q.gradient_add_error.max(),strict_retrieval_slots_checked=220*len(roster)))
    df=pd.DataFrame(result)
    df.to_csv(OUT/f'{split}_context_checks.csv',index=False)
    return df

def analytic_owen():
    """Independent exact enumeration for a four-player game with two edit groups and 340 dummies."""
    import itertools
    import sys
    sys.path.insert(0,str(ROOT/'source'))
    from run import perm_owen
    class Toy:
        def val(self,a):
            a=np.atleast_2d(a)
            return (.7*a[:,0]+.4*a[:,1]*a[:,173]-.8*a[:,172]
                    +.9*a[:,0]*a[:,1]*a[:,172]+.5*a[:,0]*a[:,1]*a[:,172]*a[:,173])
    F=Toy()
    active=np.array([0,1,172,173])
    x=np.zeros(344);x[active]=1
    exact=np.zeros_like(x)
    orders=[]
    for first,second in [(active[:2],active[2:]),(active[2:],active[:2])]:
        for outer in itertools.permutations(first):
            for inner in itertools.permutations(second):orders.append(outer+inner)
    for perm in orders:
        z=np.zeros_like(x)
        for j in perm:
            old=F.val(z).item();z[j]=x[j];exact[j]+=(F.val(z).item()-old)/len(orders)
    approx,half=perm_owen(F,x,np.zeros_like(x),726)
    blocks=exact.reshape(2,172).sum(1)
    assert np.allclose(approx.reshape(2,172).sum(1),blocks)
    assert np.all(approx[x==0]==0)
    write(OUT/'coalition_toy.json',dict(exact_owen=exact[active].tolist(),
         four_path_estimate=approx[active].tolist(),max_error=float(abs(approx-exact).max()),
         exact_group_totals=blocks.tolist(),completeness_abs_error=float(abs(approx.sum()-F.val(x).item()))))

def result_folder(folder,seed,q,level,events,geom,base=True):
    stats=pd.read_csv(folder/'fidelity.csv').set_index(['method','k'])
    assert stats.index.is_unique
    seal=read(folder/'lock.json')
    assert seal['selection_sha256']==sha(folder/'selections.json') and seal['score_sha256']==sha(folder/'scores.npz')
    assert seal['events']==events
    assert (folder/'lock.json').stat().st_mtime_ns <= (folder/'fidelity.csv').stat().st_mtime_ns
    sel=read(folder/'selections.json')
    scores=np.load(folder/'scores.npz')
    x,ref=scores['x'],scores['reference']
    assert len(x)==172*level and np.array_equal(x,q['features'][events].reshape(-1))
    assert np.array_equal(ref,np.tile(q['prior_reference'],level))
    dx=x-ref
    if base:
        g=scores['original_gradient']
        assert np.allclose(scores['original_gradinput'],g*dx)
        assert np.array_equal(scores['original_distance'],dx)
        for name in ('agop','cov','pca'):
            U=geom[name+'_basis'][:,:16]
            reconstructed=((g.reshape(level,172)@U)@U.T).reshape(-1)*dx
            assert np.allclose(scores['original_'+name],reconstructed,atol=1e-11)
    totals=pd.read_csv(folder/'event_totals.csv')
    assert sorted(totals.event.unique())==sorted(events)
    n_rows=0;decisions={}
    for r in sel:
        method,state,k=r['method'],r['state'],r['k']
        a=scores[state+'_'+method]
        ids=np.array(r['indices'])
        assert len(np.unique(ids))==k
        assert r['features']==[[events[int(j)//172],int(j)%172] for j in ids]
        assert np.array_equal(ids,np.lexsort((np.arange(len(a)),-abs(a)))[:k])
        decisions[state,method,k]=ids
        if state!='original':continue
        z=stats.loc[method,k]
        assert np.isclose(z.original-z.removed,z.signed,atol=1e-11) and np.isclose(z.comp,abs(z.signed),atol=1e-11)
        assert np.isclose(z.suff,abs(z.original-z.retained),atol=1e-11)
        assert np.isclose(z.drop_norm,np.linalg.norm(dx[ids]))
        assert np.isclose(z.dose,min(1.,.05*np.linalg.norm(dx)))
        assert np.isfinite(z.matched) if z.drop_norm else np.isnan(z.matched)
        assert np.allclose(totals[totals.method==method].attribution_total,a.reshape(level,172).sum(1),atol=1e-10)
        n_rows+=1
    assert len(stats)==n_rows
    if not base:
        base_dir=folder.parent.parent/'base'/folder.name
        with np.load(base_dir/'scores.npz') as archive:
            mid=archive['original_midpoint'].reshape(level,172)
        group=totals.event_owen_total.to_numpy()
        sq=dx.reshape(level,172)**2
        should=mid+(group-mid.sum(1))[:,None]*sq/np.maximum(sq.sum(1)[:,None],1e-30)
        assert np.allclose(scores['original_v1'],should.reshape(-1),atol=1e-12)
        assert np.allclose(should.sum(1),group,atol=1e-10)
    if base:
        owen=totals[totals.method=='owen4']
        assert np.allclose(owen.attribution_total,owen.event_owen_total,atol=1e-9)
        assert np.isclose(owen.attribution_total.sum(),owen.original.iloc[0]-owen.reference.iloc[0])
    if (folder/'stability.csv').exists():
        st=pd.read_csv(folder/'stability.csv')
        for r in st.itertuples(index=False):
            av,bv=(set(decisions[state,r.method,r.k]) for state in ('original','perturbed'))
            assert np.isclose(r.jaccard,len(av&bv)/len(av|bv))
            a,b=(scores[state+'_'+r.method] for state in ('original','perturbed'))
            assert np.isclose(r.cosine,a@b/max(1e-20,np.linalg.norm(a)*np.linalg.norm(b)))
            assert r.eligible==(abs(r.logit_change)<=.01)
    return dict(seed=seed,query=q['query'],level=level,phase=folder.parent.name,verified_groups=n_rows,absolute_max_owen_block_error=float(abs(owen.attribution_total-owen.event_owen_total).max()) if base else np.nan)

def results(split,phase):
    c=pd.read_csv(ROOT/'cohort.csv').query('split==@split')
    x=np.load(next(Path(p) for p in read(FEX1/'provenance.json')['data'] if p.endswith('edge_features.npy')),mmap_mode='r')
    rows=[]
    for seed in SEEDS:
        with np.load(FEX2/f'raw/seed{seed}/geometry.npz') as geom:
            for q in c.to_dict('records'):
                q.update(features=x,prior_reference=geom['reference'])
                for level in (1,2):
                    folder=ROOT/'runs'/split/f'seed{seed}'/str(q['query'])/phase/f'L{level}'
                    rows.append(result_folder(folder,seed,q,level,[q['source_message'],q['destination_message']][:level],geom,phase=='base'))
    audit=pd.DataFrame(rows);audit.to_csv(OUT/f'{split}_{phase}_results.csv',index=False)
    return audit

def independent_subgame(split):
    """Enumerate all 1152 orderings per restricted game, using only saved coalition logits."""
    import itertools
    rows=[]
    c=pd.read_csv(ROOT/'cohort.csv').query('split==@split').sort_values('batch').iloc[:4]
    path_orders=[]
    for group_order in [(0,1),(1,0)]:
        for p in itertools.permutations(range(4)):
            for r in itertools.permutations(range(4)):
                path_orders.append([4*group_order[0]+j for j in p]+[4*group_order[1]+j for j in r])
    positions=np.asarray(path_orders)
    powers=1<<positions
    coalitions=np.column_stack([np.zeros(len(positions),dtype=int),np.cumsum(powers,axis=1)])
    for seed in SEEDS:
        metrics=pd.read_csv(ROOT/'subgames'/split/f'seed{seed}'/'metrics.csv').set_index(['query','method'])
        for q in c['query']:
            with np.load(ROOT/'subgames'/split/f'seed{seed}'/f'q{q}.npz') as a:
                values=a['coalition_logits'];assert len(values)==256
                signed=np.diff(values[coalitions],axis=1)
                exact=np.take_along_axis(signed,np.argsort(positions,axis=1),axis=1).mean(0)
                assert len(set(a['ids']))==8 and (a['ids'][:4]<172).all() and (a['ids'][4:]>=172).all()
                err=abs(exact-a['exact']).max()
                assert err<1e-10 and abs(exact.sum()-values[-1]+values[0])<1e-10
                for method in metrics.loc[q].index:
                    phi=a[method]
                    assert np.isclose(abs(phi-exact).mean(),metrics.loc[(q,method),'mae'])
                rows.append(dict(seed=seed,query=q,n_distinct_orderings=len(positions),max_exact_discrepancy=err))
    df=pd.DataFrame(rows);df.to_csv(OUT/f'{split}_exact_owen.csv',index=False)
    return df

def candidate_check():
    seal=read(ROOT/'candidate_lock.json')
    for path,hashval in seal['procedure_sha256'].items():assert sha(ROOT/path)==hashval
    assert seal['selected']=='v1'
    qs=pd.read_csv(ROOT/'cohort.csv').query('split=="dev"')['query'].unique()
    rows=[]
    for seed in SEEDS:
        for query in qs:
            folder=ROOT/'runs/dev'/f'seed{seed}'/str(query)
            for phase,method in [('v1','v1'),('base','ig16')]:
                m=pd.read_csv(folder/phase/'L2/fidelity.csv').query('method==@method')
                cost=pd.read_csv(folder/phase/'L2/cost.csv').query('method==@method and state=="original"')
                rows.append(dict(seed=seed,query=query,method=method,comp=m.comp.mean(),suff=m.suff.mean(),secs=cost.seconds.iloc[0]))
    df=pd.DataFrame(rows).pivot(index=['seed','query'],columns='method')
    dcomp=(df['comp']['v1']-df['comp']['ig16']).mean();dsuff=(df['suff']['v1']-df['suff']['ig16']).mean()
    assert np.isclose(dcomp,seal['removal_difference']) and np.isclose(dsuff,seal['retention_error_difference'])
    assert dcomp>=-.005 and dsuff<=.005 and seal['speed_ratio']>=2
    for p in (ROOT/'runs/test').rglob('lock.json'):
        assert p.stat().st_mtime_ns>=(ROOT/'candidate_lock.json').stat().st_mtime_ns
    return dict(comp=dcomp,suff=dsuff,passed=True)

def verify_summaries():
    rows=[]
    for path in sorted((ROOT/'runs/test').glob('seed*/*/*/L2/fidelity.csv')):
        relative=path.relative_to(ROOT/'runs/test').parts
        rows.append(pd.read_csv(path).assign(seed=int(relative[0][4:]),query=int(relative[1])))
    f=pd.concat(rows);grouped=f.groupby(['query','method'])[['comp','suff','matched']].mean()
    rng=np.random.default_rng(51997);out=[]
    for m in grouped.index.get_level_values('method').unique():
        dif=grouped.xs('v1',level='method')-grouped.xs(m,level='method')
        vals=dif.to_numpy();n=len(vals);assert n==12
        boots=vals[rng.integers(n,size=(5000,n))].mean(1)
        for i,metric in enumerate(dif.columns):
            out.append(dict(method=m,metric=metric,n=n,difference=vals[:,i].mean(),lo=np.quantile(boots[:,i],.025),hi=np.quantile(boots[:,i],.975)))
    independent=pd.DataFrame(out);independent.to_csv(OUT/'heldout_paired_checks.csv',index=False)
    # Published summaries orient sufficiency contrasts toward improvement, audit table uses direct candidate minus baseline.
    published=pd.read_csv(ROOT/'tables/paired_intervals.csv').query('split=="test" and level==2').set_index(['comparator','metric'])
    for r in independent.itertuples():
        z=published.loc[r.method,r.metric]
        assert r.n==z.n and np.isclose(z.difference,r.difference*(-1 if r.metric=='suff' else 1))
    return independent


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['prior','toy','summary','decision','dev','test'])
    parser.add_argument('--results',default=None)
    parser.add_argument('--subgame',action='store_true')
    args=parser.parse_args()
    if args.phase=='prior':prior()
    elif args.phase=='toy':analytic_owen()
    elif args.phase=='decision':print(candidate_check())
    elif args.phase=='summary':print(verify_summaries().round(5).to_string(index=False))
    elif args.subgame:print(independent_subgame(args.phase).to_string(index=False))
    elif args.results is not None:
        print(results(args.phase,args.results).groupby('level').verified_groups.sum().to_string())
    else:print(check_contexts(args.phase).to_string(index=False))
