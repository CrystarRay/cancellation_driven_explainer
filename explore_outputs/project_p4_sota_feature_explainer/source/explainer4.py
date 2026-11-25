"""Callable historical explainer for native Wikipedia TGN and Reddit TGAT manifests."""
from search4 import *
from explainer_p3 import validate as validate_p3
def registered_history(ds,query,history):
    rec=history if history is not None else next((r for r in read('COHORT_MANIFEST.json') if r['dataset']==ds and r['query']==query),None)
    if rec is None:raise ValueError('Supply the native history enrollment for this query')
    if len(rec['eval_ids'])<160 or len(set(rec['eval_ids']))!=len(rec['eval_ids']) or set(rec['fit_ids'])&set(rec['eval_ids']):raise ValueError('Invalid withheld donor bank')
    validate_p3(dict(rec,eval_ids=rec['eval_ids'][:160]),ds,query)
    times=p.wiki_index().time if ds=='wiki' else p.assets()[1].set_index('e_idx').ts
    if times.loc[rec['eval_ids']].max()>=rec['time']:raise ValueError('Reference chronology violation')
    return rec
def bound(cfg):
    if cfg.start in ['mask','mask2','prox']:mask=7*cfg.refs
    else:mask=0
    if not cfg.verify_start and cfg.rounds==0 and cfg.probes==1:return 1+cfg.refs*int(cfg.target)+mask
    return 1+cfg.refs*int(cfg.target)+cfg.probes*cfg.refs*(cfg.rounds+1)+mask+cfg.rounds*cfg.refs*(2 if cfg.move=='beam' else 1)*int(cfg.refresh!='never')
class TemporalFeatureExplainerP4:
    def __init__(self,dataset='wiki',seed=None,feature_budget=8,compute_budget=32):
        self.seed=(11 if dataset=='wiki' else 0) if seed is None else seed
        if dataset not in ['wiki','reddit'] or self.seed not in ([11,29,47] if dataset=='wiki' else [0]):raise ValueError('Unknown frozen model')
        self.cfg=Config(**read('locks/freeze.json')['configs']['P4'])
        if feature_budget not in K or compute_budget<bound(self.cfg):raise ValueError('Unsupported feature budget or insufficient native world budget')
        self.ds,self.k,self.cap=dataset,feature_budget,compute_budget
    def explain(self,query_id,history=None,evaluate_unseen=True):
        t=time.perf_counter();rec=registered_history(self.ds,query_id,history);g=game(rec,self.seed,len(rec['cols']));prep=time.perf_counter()-t
        t0=time.perf_counter();s,tr,info,c=solve(g,self.k,self.cfg);sel=time.perf_counter()-t0;counts=g.counts()
        assert counts[0]<=self.cap and len(set(s))==self.k
        rr=add_withheld(g) if evaluate_unseen else [0,1,2]
        t0=time.perf_counter();keep=g.evaluate([s],rr)[0];remove=g.evaluate([s],rr,False)[0];vtime=time.perf_counter()-t0
        error=abs(g.y-keep);delta=g.y-remove;target=1 if g.y>=0 else -1
        features=[]
        for i in s:
            addr=int(g.cols[i]);event,j=divmod(addr,172)
            features.append(dict(event_id=int(g.events[event]),feature_index=j,factual_value=float(g.x[addr]),fit_mean=float(g.refs[0,addr]),signed_attribution=float(c[i])))
        return dict(query_id=query_id,dataset=self.ds,seed=self.seed,source=rec['source'],destination=rec['destination'],timestamp=rec['time'],factual_logit=g.y,feature_budget=self.k,selected_features=features,eligible_events=g.events,eligible_columns=g.cols,selected_mask=np.isin(np.arange(g.n),s),
          signed_definition='Full factual historical logit gradient times factual value minus the fit mean. First-order approximation to observed-background signed singleton removal.',
          reference_definition='Fitting mean of 160 prior events and two earlier empirical donors on the common panel. Distinct empirical eligible vectors for verification.',
          fitting_donors=rec['fit_ids'],search_reference_ids=[g.ids[i] for i in info['panel']],verification_reference_ids=[g.ids[i] for i in rr],retention_results=dict(keep_logits=keep,error=error,panel_mean=error[:3].mean(),panel_max=error[:3].max()),
          removal_results=dict(remove_logits=remove,signed=delta,oriented=target*delta,absolute=abs(delta)),reference_results=stats(g.y,keep,remove) if evaluate_unseen else None,
          search_trace=tr,forward_evaluations=g.rows,selection_worlds=int(counts[0]),verification_worlds=int(g.rows-counts[0]),backward_evaluations=g.reverse,gradient_worlds=g.grows,
          setup_seconds=prep,selection_seconds=sel,verification_seconds=vtime,runtime_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('dataset',choices=['wiki','reddit']);a.add_argument('query',type=int);a.add_argument('--seed',type=int);a.add_argument('-k',type=int,default=8);a.add_argument('--out',type=Path,required=True)
    v=a.parse_args();save(v.out.resolve(),TemporalFeatureExplainerP4(v.dataset,v.seed,v.k).explain(v.query))
