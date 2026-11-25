"""Public interface for frozen P6 historical explanations on registered native histories."""
from common6 import *
from search6 import Policy,solve
class TemporalFeatureExplainerP6:
    def __init__(self,dataset='wiki',seed=None,feature_budget=8,candidate_width=1152,compute_budget=None):
        if dataset not in DS:raise ValueError('Expected wiki or reddit')
        self.dataset=dataset;self.seed=(11 if dataset=='wiki' else 0) if seed is None else seed
        if self.seed not in ([11,29,47] if dataset=='wiki' else [0]):raise ValueError('Checkpoint not enrolled')
        self.k=int(feature_budget);self.width=int(candidate_width)
        if self.k not in K or self.width not in WIDTH:raise ValueError('Unregistered feature budget or width')
        self.policy=Policy(**get('locks/final.json')['policy'])
        if compute_budget is not None and compute_budget<self.policy.budget:raise ValueError('Requested ceiling is below frozen configuration')
    def explain(self,query_id,history=None,evaluate_unseen=True):
        start=time.perf_counter();r=next((r for r in get('locks/cohorts.json') if r['dataset']==self.dataset and r['query']==query_id),None)
        if r is None:raise ValueError('Expected a P6 enrolled native historical query ID')
        if history is not None and history!=r:raise ValueError('History must match the enrolled chronological query manifest')
        p.native.queries=p.wiki_index
        pool=pools()[self.dataset,query_id][str(self.width)];g=game(r,self.seed,self.width,pool)
        prep=time.perf_counter()-start;tick=time.perf_counter();z,tr,aux,credits=solve(g,self.k,self.policy);select_s=time.perf_counter()-tick;counts=g.counts().copy()
        rr=enroll5.withheld(g) if evaluate_unseen else [0,1,2]
        tick=time.perf_counter();keep=g.evaluate([z],rr)[0];remove=g.evaluate([z],rr,False)[0];verify_s=time.perf_counter()-tick
        panel=abs(keep[:3]-g.y);direction=1 if g.y>=0 else -1
        meta_path=(ROOT if r['split']!='dev' else P5)/f'census/{self.dataset}_{query_id}.csv.gz'
        meta=pd.read_csv(meta_path,usecols=['event','timestamp','route']).set_index('event')
        assignments=[]
        for i in z:
            col=g.cols[i];e=int(g.events[col//172]);route=meta.loc[e]
            assignments.append(dict(event_id=e,feature_index=int(col%172),factual_value=float(g.x[col]),reference_value=float(g.refs[0,col]),signed_attribution=float(credits[i]),timestamp=float(route.timestamp),dependency=route.route,provenance='minimum measured panel error among verified proposals'))
        where={'empty_panel':'all eligible coordinates replaced by fitting mean','empty_mean':'all eligible coordinates replaced by fitting mean','factual':'factual history','ig3':'three-point quadrature on the fitting-mean to factual path'}[self.policy.origin]
        return dict(query_id=query_id,source=r['source'],destination=r['destination'],timestamp=r['time'],dataset=self.dataset,seed=self.seed,feature_budget=self.k,width=self.width,eligible_events=g.events,eligible_columns=g.cols,selected_mask=np.isin(np.arange(g.n),z),selected_features=assignments,
          signed_definition='Original raw-feature logit derivative at '+where+' times the factual-minus-fitting-mean coordinate difference.',factual_logit=g.y,reference_definition='Fitting mean of the 160 earlier rows in the enrollment manifest and two empirical donors; unseen metrics use eight value-disjoint donors.',fit_ids=r['fit_ids'],verification_reference_ids=[g.ids[i] for i in rr],
          retention_results=dict(keep_logits=keep,panel_mean=panel.mean(),panel_worst=panel.max()),removal_results=dict(remove_logits=remove,signed=g.y-remove,predicted_class_suppression=direction*(g.y-remove),absolute=abs(g.y-remove)),reference_results=c.stats(g.y,keep,remove) if evaluate_unseen else None,
          search_trace=tr,forward_evaluations=g.rows,selection_worlds=int(counts[0]),verification_worlds=int(g.rows-counts[0]),backward_evaluations=int(counts[2]),gradient_worlds=int(counts[3]),runtime_seconds=time.perf_counter()-start,selection_seconds=select_s,verification_seconds=verify_s,context_seconds=prep,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache=dict(policy='shared factual native states' if self.dataset=='wiki' else 'native temporal-neighbor tree',affected_updates=getattr(g.fn,'n_updates',None)))
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('dataset',choices=DS);a.add_argument('query',type=int);a.add_argument('--seed',type=int);a.add_argument('-k',type=int,default=8);a.add_argument('-d',type=int,default=1152);a.add_argument('--out',required=True,type=Path)
    args=a.parse_args();dest=args.out.resolve()
    if dest.exists():raise FileExistsError(dest)
    put(dest,TemporalFeatureExplainerP6(args.dataset,args.seed,args.k,args.d).explain(args.query))
