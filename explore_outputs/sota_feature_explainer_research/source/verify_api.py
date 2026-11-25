from explainer_p import *
import json,ast
from p_core import sha
from anchored_p import exchanges,best_swap
def run():
    rows=[]
    for data in ['wikipedia','reddit']:
        if data=='wikipedia':
            queries=registry().query("split=='test'").index[[0,-1]]
        else:queries=pd.read_csv(ROOT/'tables/reddit_queries.csv')['query'].iloc[[0,-1]]
        for q in queries:
            query=int(q);s=11 if data=='wikipedia' else 0
            ex=TemporalFeatureExplainer(s,8,dataset=data).explain(query);write(f'traces/api_{data}_{query}.json',ex)
            folder=ROOT/'runs'/('test' if s else 'reddit')/(f'{q}_{s}' if s else str(q))
            arr=np.load(folder/'scores.npz');lock=json.loads((folder/'revision_lock.json').read_text())['selections'][str(('anchored',8))]
            expected={(int(arr['events'][a//172]),int(a%172)) for a in arr['columns'][lock]}
            assert expected=={(f['event_id'],f['feature_index']) for f in ex['selected_features']}
            row=pd.read_csv(folder/'revised.csv').query("method=='anchored' and k==8").iloc[0]
            assert abs(row.worst-ex['retention_error'])<1e-6 and ex['native_worlds']==29 and ex['backward_calls']==1
            assert all(abs(arr['gradient'][0,i]-f['signed_attribution'])<1e-7 for i,f in zip(lock,ex['selected_features']))
            rows.append(dict(query=q,dataset=data,seconds=ex['runtime'],setup=ex['context_seconds'],worlds=ex['native_worlds'],error=abs(row.worst-ex['retention_error'])))
    pd.DataFrame(rows).to_csv(ROOT/'tables/api_validation.csv',index=False)
if __name__=='__main__':run()
