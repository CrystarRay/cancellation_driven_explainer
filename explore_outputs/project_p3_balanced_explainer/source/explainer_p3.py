"""Public historical feature selection on registered or structurally validated native queries."""
from solver3 import *
def validate(rec,ds,q):
    if rec['dataset']!=ds or rec['query']!=q:raise ValueError('Query and history mismatch')
    events=rec['events'];cols=rec['cols']
    if len(set(events))!=3 or len(events)!=3 or len(cols) not in (72,96) or len(set(cols))!=len(cols) or not all(isinstance(i,(int,np.integer)) and 0<=i<516 for i in cols):raise ValueError('Invalid original event-feature addresses')
    if len(rec['fit_ids'])!=160 or len(rec['eval_ids'])!=160 or set(rec['fit_ids'])&set(rec['eval_ids']):raise ValueError('Invalid donor banks')
    if ds=='wiki':
        p.native.queries=p.wiki_index;df=p.wiki_index();row=df.loc[q];_,tree,m=p.native.query_structure(q)
        past=set(np.r_[tree['edges1'].ravel(),tree['edges2'].ravel(),p.native.schedule()[6][:len(m)][m]])
        meta=int(row.source),int(row.destination),float(row.time);times=df.time
        if int(row.batch)!=rec['batch']:raise ValueError('Native batch mismatch')
    else:
        net,frame=p.assets();df=frame.set_index('e_idx');row=df.loc[q];meta=int(row.u),int(row.i),float(row.ts);times=df.ts
        _,ed,_=net.ngh_finder.get_temporal_neighbor(np.array(meta[:2]),np.repeat(meta[2],2),10);past=set(ed.ravel())
    if meta!=(rec['source'],rec['destination'],rec['time']) or not set(events)<=past or times.loc[events+rec['fit_ids']+rec['eval_ids']].max()>=meta[2]:raise ValueError('Invalid historical query context')
class TemporalFeatureExplainerP3:
    def __init__(self,dataset='wiki',seed=None,feature_budget=8,compute_budget=40):
        self.seed=(11 if dataset=='wiki' else 0) if seed is None else seed
        if dataset not in ('wiki','reddit') or self.seed not in ((11,29,47) if dataset=='wiki' else (0,)):raise ValueError('Unregistered model')
        if feature_budget not in K:raise ValueError('Unregistered cardinality')
        cfg=Policy(**read('locks/freeze.json')['variants']['P3'])
        panel=cfg.panel_size;probes=(2 if cfg.second else 1)*(cfg.rounds+1)
        bound=1+panel+2*panel*probes+(panel*cfg.rounds if cfg.fresh!='never' else 0)+(18 if cfg.init.startswith('mask') else 0)
        if compute_budget<bound:raise ValueError(f'Selection requires a budget of {bound} native worlds plus independent verification')
        self.ds,self.k,self.cfg,self.budget=dataset,feature_budget,cfg,compute_budget
    def explain(self,query_id,history=None,evaluate_unseen=True):
        start=time.perf_counter()
        rec=history if history is not None else next((r for r in read('locks/cohorts.json') if r['query']==query_id and r['dataset']==self.ds),None)
        if rec is None:raise ValueError('Provide a native enrollment-format history manifest for this query')
        validate(rec,self.ds,query_id);g=open_game(rec,self.seed);setup=time.perf_counter()-start;t=time.perf_counter()
        s,tr,aux,c=search(g,self.k,self.cfg);selection=time.perf_counter()-t;counts=g.counts();assert counts[0]<=self.budget
        rr=[0,1,2]
        if evaluate_unseen:
            g.refs,g.ids=p.reference_rows(rec,g.x,True);g.dx=g.x-g.refs;rr+=list(range(25,33))
        t=time.perf_counter();keep=g.evaluate([s],rr)[0];remove=g.evaluate([s],rr,False)[0];verification=time.perf_counter()-t
        d=g.y-remove;err=abs(g.y-keep);sup=(-1 if g.y<0 else 1)*d
        feats=[]
        for i in s:
            addr=int(g.cols[i]);e,j=divmod(addr,172)
            feats.append(dict(event_id=int(g.events[e]),feature_index=j,factual_value=g.x[addr],fitting_mean=g.refs[0,addr],signed_attribution=c[i]))
        return dict(query_id=query_id,dataset=self.ds,seed=self.seed,source=rec['source'],destination=rec['destination'],timestamp=rec['time'],factual_logit=g.y,
            selected_features=feats,feature_budget=self.k,eligible_addresses=rec['cols'],event_ids=g.events,selected_mask=np.isin(range(g.n),s).tolist(),
            signed_definition='Factual logit derivative times factual value minus the fitting mean, a first-order singleton removal estimate.',
            objective=self.cfg.rule,configuration=asdict(self.cfg),reference_specification='Global mean of 160 earlier IDs and distinct-value empirical historical rows. Only eligible coordinates change.',
            fit_ids=rec['fit_ids'],verification_reference_ids=[g.ids[i] for i in rr],selection_panel_ids=[g.ids[i] for i in aux['panel']],
            sufficiency=dict(keep_logits=keep,errors=err,in_mean=err[:3].mean(),in_worst=err[:3].max()),
            comprehensiveness=dict(remove_logits=remove,signed_logit_change=d,oriented=sup,absolute=abs(d),floor=floor(self.ds),attained=bool(min(sup[:3])>=floor(self.ds))),
            reference_robustness=dict(mean=err[3:].mean(),cvar75=np.sort(err[3:])[-2:].mean(),worst=err[3:].max()) if evaluate_unseen else None,
            search_trace=tr,selection_worlds=int(counts[0]),verification_worlds=int(g.rows-counts[0]),forward_evaluations=g.rows,backward_evaluations=g.reverse,
            differentiated_worlds=g.grows,setup_seconds=setup,selection_seconds=selection,verification_seconds=verification,runtime_seconds=time.perf_counter()-start,process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('dataset',choices=['wiki','reddit']);ap.add_argument('query_id',type=int);ap.add_argument('--seed',type=int);ap.add_argument('-k',type=int,default=8);ap.add_argument('--out',required=True)
    a=ap.parse_args();write(Path(a.out).resolve(),TemporalFeatureExplainerP3(a.dataset,a.seed,a.k).explain(a.query_id))
