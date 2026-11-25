"""Public interface to the frozen historical subset selector."""
from search import *
class TemporalFeatureExplainerP2:
    def __init__(self,dataset='wiki',seed=None,feature_budget=8,compute_budget=40):
        if dataset not in ('wiki','reddit'):raise ValueError('Expected wiki or reddit')
        self.seed=(11 if dataset=='wiki' else 0) if seed is None else int(seed)
        if self.seed not in ((11,29,47) if dataset=='wiki' else (0,)):raise ValueError('Unknown frozen checkpoint')
        if feature_budget not in BUDGETS:raise ValueError('Supported cardinalities are 4, 8, 16 and 32')
        self.cfg=Config(**load('locks/freeze.json')['configs']['final'])
        if compute_budget<28:raise ValueError('Reserve 28 selection worlds for the frozen procedure; verification is additional')
        self.dataset,self.k,self.cap=dataset,feature_budget,compute_budget
    def explain(self,query_id,history=None,evaluate_unseen=True):
        """history is an optional registered-format native query with three qualified donor IDs."""
        t=time.perf_counter()
        rec=history if history is not None else next((r for r in queries() if r['dataset']==self.dataset and r['query']==query_id),None)
        if rec is None:raise ValueError('Supply a native historical query manifest for an unenrolled query')
        if rec['query']!=query_id or rec['dataset']!=self.dataset:raise ValueError('Query or model mismatch')
        if len(set(rec['events']))!=3 or len(set(rec['cols']))!=72 or min(rec['cols'])<0 or max(rec['cols'])>=516:raise ValueError('Invalid three-event feature pool')
        if history is not None:
            if self.dataset=='wiki':
                frame=wiki_index();obs=frame.loc[query_id]
                if (int(obs.source),int(obs.destination),float(obs.time),int(obs.batch))!=(rec['source'],rec['destination'],rec['time'],rec['batch']):raise ValueError('Native query metadata mismatch')
                native.queries=wiki_index;_,tree,needed=native.query_structure(query_id)
                past=set(np.r_[tree['edges1'].ravel(),tree['edges2'].ravel(),native.schedule()[6][:len(needed)][needed]])
                times=frame.time
            else:
                net,frame=assets();frame=frame.set_index('e_idx');obs=frame.loc[query_id]
                if (int(obs.u),int(obs.i),float(obs.ts))!=(rec['source'],rec['destination'],rec['time']):raise ValueError('Native query metadata mismatch')
                _,edges,_=net.ngh_finder.get_temporal_neighbor(np.array([rec['source'],rec['destination']]),np.repeat(rec['time'],2),10)
                past=set(edges.ravel());times=frame.ts
            if not set(rec['events'])<=past or max(times.loc[rec['events']])>=rec['time']:raise ValueError('Ineligible historical donor')
            if set(rec['fit_ids'])&set(rec['eval_ids']) or max(times.loc[rec['fit_ids']+rec['eval_ids']])>=rec['time']:raise ValueError('Reference bank overlap or chronology violation')
        g=game(rec,self.seed);setup=time.perf_counter()-t;tau=load('locks/floors.json')[self.dataset][str(self.k)]
        start=time.perf_counter();s,tr,info,c=solve(g,self.k,self.cfg,tau)
        sel_s=time.perf_counter()-start;counts=g.counts().copy();assert counts[0]<=self.cap
        # Omit the selector's internal zero placeholder when removal was never probed.
        tr=[{key:value for key,value in item.items() if key!='suppression' or 'removed_logits' in item} for item in tr]
        start=time.perf_counter();rr=[0,1,2]
        if evaluate_unseen:
            g.refs,g.ids=reference_rows(rec,g.x,True);g.dx=g.x-g.refs;rr+=list(range(25,33))
        keep=g.evaluate([s],rr)[0];removed=g.evaluate([s],rr,False)[0];delta=g.y-removed
        err=abs(g.y-keep);sign=1 if g.y>=0 else -1
        features=[]
        for i in s:
            addr=int(g.cols[i]);e,j=divmod(addr,172)
            features.append(dict(event_id=g.events[e],feature_index=j,factual=float(g.x[addr]),fitting_mean=float(g.refs[0,addr]),signed_attribution=float(c[i])))
        return dict(dataset=self.dataset,query_id=query_id,source=rec['source'],destination=rec['destination'],timestamp=rec['time'],predictor_seed=self.seed,y=g.y,feature_budget=self.k,selected_features=features,
            signed_definition='factual full-history gradient times factual minus fitting mean; linear estimate of the signed target-logit singleton effect',
            objective='average verified panel retention discrepancy; suppression floor evaluated separately',reference_specification='fitting mean and two earlier distinct empirical vectors; replacements affect eligible addresses only',
            reference_ids=[g.ids[i] for i in rr],fit_mean_donors=rec['fit_ids'],candidate_events=rec['events'],candidate_columns=rec['cols'],
            threshold=tau,met_floor=bool(min(sign*delta[:3])>=tau),sufficiency_error=float(err[:3].max()),comprehensiveness=float(min(sign*delta[:3])),
            reference_keep_logits=keep.tolist(),reference_remove_logits=removed.tolist(),reference_signed_removal=delta.tolist(),
            unseen_reference_results=dict(mean=float(err[3:].mean()),worst=float(err[3:].max()),q90=float(np.quantile(err[3:],.9))) if evaluate_unseen else None,
            selection_worlds=int(counts[0]),verification_worlds=int(g.rows-counts[0]),backward_calls=int(counts[2]),gradient_worlds=int(counts[3]),selection_batches=int(counts[1]),verification_batches=int(g.calls-counts[1]),
            setup_seconds=setup,selection_seconds=sel_s,verification_seconds=time.perf_counter()-start,runtime_seconds=time.perf_counter()-t,process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,trajectory=tr,details=info)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('dataset',choices=['wiki','reddit']);p.add_argument('query',type=int);p.add_argument('--seed',type=int);p.add_argument('-k',type=int,default=8);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();dump(a.out,TemporalFeatureExplainerP2(a.dataset,a.seed,a.k).explain(a.query))
