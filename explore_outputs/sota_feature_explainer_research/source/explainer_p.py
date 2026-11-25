"""Run the frozen six-proposal multi-reference historical subset explainer."""
import argparse
from anchored_p import adaptive
from game_p import Game,context,registry,pd,ROOT,BUDGETS,write,time,np,resource,expit
class TemporalFeatureExplainer:
    def __init__(self,seed=11,feature_budget=8,compute_budget=6,dataset='wikipedia'):
        if feature_budget not in BUDGETS or compute_budget!=6:
            raise ValueError('Validated settings are k = 4, 8, 16, 32 and six candidate masks.')
        if dataset not in ('wikipedia','reddit'):raise ValueError('Unknown dataset')
        self.seed,self.k,self.dataset=seed,feature_budget,dataset
    def explain(self,query_id,history=None,donors=None):
        """history may be a qualified Game on a new query, in the same coordinate conventions."""
        t=time.perf_counter()
        if history is not None and donors is not None:
            raise ValueError('Specify a qualified history game or explicit donor IDs')
        if self.dataset=='wikipedia' and self.seed not in (11,29,47):raise ValueError('Unqualified Wikipedia seed')
        if history is not None:
            game=history
        elif donors is not None or (self.dataset=='wikipedia' and query_id not in registry().index) or (self.dataset=='reddit' and query_id not in pd.read_csv(ROOT/'tables/reddit_queries.csv')['query'].values):
            from serve_p import prepare
            game=prepare(query_id,self.seed,self.dataset,donors)
        elif self.dataset=='wikipedia':
            if self.seed not in (11,29,47):raise ValueError('Unqualified Wikipedia seed')
            fn,cols=context(query_id,self.seed);game=Game(fn,cols)
        else:
            from reddit_p import RedditRows
            rec=pd.read_csv(ROOT/'tables/reddit_queries.csv').set_index('query').loc[query_id].to_dict()
            fn=RedditRows(dict(query=query_id,**rec));game=Game(fn,fn.cols,fn.references)
        if game.fn.query!=query_id or len(game.refs)<4 or self.k>=game.n:
            raise ValueError('Mismatched query, reference panel or feature budget')
        prep=time.perf_counter()-t
        count=game.counts().copy();g=game.grad(game.x[None])[0]
        credits=game.dx[:3,game.cols]*g[game.cols]
        target=game.y-game.value(game.refs[:3]);s,trace=adaptive(game,credits,target,self.k,'anchored',query_id)
        search=game.counts()-count
        keep=game.evaluate([s],[0,1,2,3])[0];rem=game.y-game.evaluate([s],[0,1,2],False)[0]
        def address(i):
            e,j=divmod(int(game.cols[i]),172)
            return dict(event_id=int(game.events[e]),feature_index=j)
        return dict(query_id=int(query_id),predictor_seed=int(game.fn.seed),dataset=self.dataset,
            reference_order=['fit mean','first empirical fitting donor','last empirical fitting donor','held-out middle donor'],
            objective='minimize maximum absolute retained logit error on first three references',
            attribution_definition='observed full-path gradient times factual minus reference, singleton linear estimate',
            selected_features=[dict(**address(i),signed_attribution=float(credits[0,i]),signed_panel=credits[:,i].tolist()) for i in s],
            candidates=[address(i) for i in range(game.n)],prediction=game.y,removal_effect=float(rem[0]),
            retention_error=float(max(abs(keep[:3]-game.y))),keep_logits=keep.tolist(),signed_removals=rem.tolist(),
            removal_probability=float(expit(game.y)-expit(game.y-rem[0])),search_trace=trace,runtime=time.perf_counter()-t,
            context_seconds=prep,process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            native_forward_calls=int((game.counts()-count)[1]),native_worlds=int((game.counts()-count)[0]),search_worlds=int(search[0]),backward_calls=int(search[2]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('query',type=int);p.add_argument('--dataset',default='wikipedia');p.add_argument('--seed',default=11,type=int);p.add_argument('-k',default=8,type=int);p.add_argument('--out',required=True)
    args=p.parse_args();write(args.out,TemporalFeatureExplainer(args.seed,args.k,dataset=args.dataset).explain(args.query))
