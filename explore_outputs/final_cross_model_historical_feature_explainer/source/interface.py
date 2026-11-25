"""Callable shared by every qualified historical feature game."""
from hosts import Host,game,read,ROOT,EXP,Policy,solve,np,time,resource,dump
class HistoricalFeatureExplainer:
    def __init__(self,dataset,model,seed):
        if dataset not in {'wiki','reddit','uci'} or model not in {'TGN','TGAT'}:
            raise ValueError('Choose one of the six registered dataset/model pairs.')
        seeds=[11,29,47] if (dataset,model)==('wiki','TGN') else [7821 if dataset=='uci' else 0]
        if seed not in seeds:raise ValueError(f'Available checkpoint identifiers are {seeds}.')
        self.host=Host(dataset,model,seed)
        self.policy=Policy(**read(EXP/'project_p6_retained_state_search/locks/final.json')['policy'])
        self.cohort={r['query']:r for r in read(ROOT/f'configs/{dataset}_cohort.json')}
        self.times=self.host.df.set_index('e_idx').ts
    def explain(self,query_id,width,k):
        if query_id not in self.cohort:raise ValueError('Expected a registered target ID.')
        r=self.cohort[query_id]
        if str(width) not in r['pools'] or k not in (4,8,16,32) or k>=width:
            raise ValueError('Choose a registered width and a feature budget strictly below that width.')
        t=time.perf_counter();h=self.host;g=game(h,r,width)
        setup=time.perf_counter()-t;start=time.perf_counter();selected,trace,_,credit=solve(g,k,self.policy)
        duration=time.perf_counter()-start;worlds,_,back,deriv=g.counts()
        held=np.tile(g.x,(8,1));dim=h.raw.shape[1];held[:,g.cols]=h.raw[np.ix_(r['withheld'],g.cols%dim)]
        g.refs=np.vstack([g.refs,held]);g.dx=g.x-g.refs;ids=[0,1,2,*range(25,33)];keep=g.evaluate([selected],ids)[0];remove=g.evaluate([selected],ids,False)[0]
        err=abs(keep-g.y);signed=(1 if g.y>=0 else -1)*(g.y-remove)
        def feature(i):
            col=g.cols[i];event=g.events[col//dim]
            return dict(event_id=event,feature_index=col%dim,timestamp=self.times.loc[event],factual_value=g.x[col],
                        signed_attribution=credit[i],reference_values=g.refs[ids,col],provenance='past-only derived channel' if h.ds=='uci' else 'released JODIE edge channel')
        return dict(query=query_id,seed=h.seed,model=h.arch,dataset=h.ds,width=width,k=k,factual_logit=g.y,selected_features=[feature(i) for i in selected],
                    reference_ids=['mean',*r['fit'][:2],*r['withheld']],reference_mean_source_ids=r['fit_ids'],credit_definition='gradient of the logit at the fitting-mean all-replaced history times factual-minus-mean',
                    retention_results=dict(fitting_mean=err[:3].mean(),fitting_worst=err[:3].max(),withheld_mean=err[3:].mean(),withheld_upper_quarter=np.sort(err[3:])[-2:].mean()),
                    removal_results=dict(orientation=1 if g.y>=0 else -1,mean_signed=signed[:3].mean(),mean_absolute=abs(signed[:3]).mean()),
                    keep=keep,remove=remove,search_trace=trace,selection_worlds=worlds,backward_calls=back,differentiated_worlds=deriv,verification_worlds=22,
                    context_s=setup,selection_s=duration,total_online_s=time.perf_counter()-t,process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    import sys
    ds,model,s,q,d,k=sys.argv[1:];out=HistoricalFeatureExplainer(ds,model,int(s)).explain(int(q),int(d),int(k))
    import json
    print(json.dumps(out,default=lambda x:np.asarray(x).tolist(),indent=2))
