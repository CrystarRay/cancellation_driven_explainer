"""Serve the frozen selector on registered or caller-enrolled native historical feature games."""
from explainer6 import TemporalFeatureExplainerP6 as RegisteredExplainer
from common6 import canonical, census5, old, p, np, torch, time, resource
from search6 import solve

class TemporalFeatureExplainerP6(RegisteredExplainer):
    """An explicit history supplies original event-feature addresses and earlier donor IDs."""
    def explain(self, query_id, history=None, evaluate_unseen=True):
        if history is None or 'addresses' not in history:
            return super().explain(query_id, history, evaluate_unseen)
        start = time.perf_counter()
        p.native.queries = p.wiki_index
        if self.dataset == 'wiki':
            q = p.wiki_index().loc[query_id]
            rec = dict(source=int(q.source), destination=int(q.destination), time=float(q.time), batch=int(q.batch))
        else:
            q = p.assets()[1].set_index('e_idx').loc[query_id]
            rec = dict(source=int(q.u), destination=int(q.i), time=float(q.ts), batch=-1)
        rec.update(dataset=self.dataset, query=query_id)
        addresses = list(map(tuple, history['addresses']))
        if len(addresses) != self.width or len(set(addresses)) != self.width:
            raise ValueError('Expected one unique original address per eligible coordinate')
        if any(not isinstance(v, (int,np.integer)) for address in addresses for v in address) or any(len(a)!=2 or not 0<=a[1]<172 for a in addresses):
            raise ValueError('An address requires an integer event ID and raw index from 0 through 171')
        events = list(dict.fromkeys(e for e,_ in addresses))
        native_rows,_ = (census5.wiki if self.dataset=='wiki' else census5.reddit)(rec)
        routes = {row[0]:row[1] for row in native_rows}
        if not set(events)<=routes.keys():raise ValueError('Candidate event outside native dependencies')
        fit = list(history['fit_ids'])
        panel = list(history['fit_reference_ids'])
        unseen = list(history.get('unseen_ids',[])) if evaluate_unseen else []
        if len(set(fit))!=160 or len(panel)!=24 or not set(panel)<=set(fit):
            raise ValueError('Expected 160 distinct fitting rows and 24 fitting donors')
        if evaluate_unseen and (len(unseen)!=8 or set(fit)&set(unseen)):
            raise ValueError('Expected eight held-out original donor IDs disjoint from fitting')
        timeline=old.timeindex(self.dataset)
        if not (timeline.loc[list(set(events+fit+panel+unseen))]<rec['time']).all():
            raise ValueError('Every candidate and donor must precede the target')
        local=np.array([j for _,j in addresses]);cols=np.array([172*events.index(e)+j for e,j in addresses])
        raw=p.raw(self.dataset);mean=np.asarray(raw[fit],float).mean(0)
        fit_values=np.vstack([mean,raw[panel]])
        if len({canonical(v[local]) for v in fit_values})!=25:raise ValueError('Duplicate fitting panel values')
        if unseen:
            blocked={canonical(v[local]) for v in np.vstack([mean,raw[fit]])}
            held={canonical(v[local]) for v in raw[unseen]}
            if len(held)!=8 or blocked&held:raise ValueError('Duplicate held-out values at eligible coordinates')
        rec.update(events=events,cols=cols.tolist())
        fn=p.native.get_context(self.seed,query_id,tuple(events)) if self.dataset=='wiki' else p.RedditThree(rec)
        x=fn.x.numpy()
        def expand(rows):
            values=np.tile(x,(len(rows),1));values[:,cols]=rows[:,local];return values
        refs=expand(fit_values);fn.ref=torch.from_numpy(refs[0].copy());g=p.Game(fn,cols,refs);g.rec=rec
        prep=time.perf_counter()-start;tick=time.perf_counter()
        chosen,trace,_,credit=solve(g,self.k,self.policy);select_s=time.perf_counter()-tick;counts=g.counts().copy()
        check=[0,1,2]
        if unseen:
            g.refs=np.vstack([g.refs,expand(raw[unseen])]);g.dx=g.x-g.refs;check+=list(range(25,33))
        tick=time.perf_counter();keep=g.evaluate([chosen],check)[0];remove=g.evaluate([chosen],check,False)[0];delta=g.y-remove;err=abs(g.y-keep)
        features=[]
        for i in chosen:
            e,j=addresses[i];features.append(dict(event_id=int(e),feature_index=int(j),timestamp=float(timeline.loc[e]),dependency=routes[e],
                factual_value=float(x[cols[i]]),reference_value=float(mean[j]),signed_attribution=float(credit[i]),provenance='verified candidate minimizing panel mean retained error'))
        ver=time.perf_counter()-tick
        return dict(query_id=query_id,dataset=self.dataset,seed=self.seed,source=rec['source'],destination=rec['destination'],timestamp=rec['time'],factual_logit=g.y,
            feature_budget=self.k,width=self.width,eligible_events=events,eligible_columns=cols,selected_mask=np.isin(np.arange(self.width),chosen),selected_features=features,fit_ids=fit,
            signed_definition='Fitting-mean empty-keep raw-input derivative times factual-minus-mean coordinate difference.',reference_definition='Mean of fitting rows and two fitting donors for selection; held-out donors for independent verification.',verification_reference_ids=[-1,*panel[:2],*unseen],
            retention_results=dict(keep_logits=keep,panel_mean=err[:3].mean(),panel_worst=err[:3].max()),removal_results=dict(remove_logits=remove,signed=delta,predicted_class_suppression=(1 if g.y>=0 else -1)*delta,absolute=abs(delta)),
            reference_results=dict(unseen=err[3:].mean(),tail=np.sort(err[3:])[-2:].mean()) if unseen else None,
            forward_evaluations=g.rows,backward_evaluations=int(counts[2]),selection_worlds=int(counts[0]),verification_worlds=int(g.rows-counts[0]),gradient_worlds=int(counts[3]),search_trace=trace,
            context_seconds=prep,selection_seconds=select_s,verification_seconds=ver,runtime_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            cache=dict(policy='shared native history',affected_updates=getattr(fn,'n_updates',None)))
