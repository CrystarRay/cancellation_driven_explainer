from analysis_p import *
from scipy.stats import spearmanr
def run():
    df=pd.read_csv(ROOT/'tables/all_results.csv')
    sels=pd.read_csv(ROOT/'tables/feature_selections.csv');don=pd.read_csv(ROOT/'tables/donors.csv')
    table('selection_by_depth',sels.merge(don[['query','event','category','depth']],on=['query','event']).groupby(['split','category','k']).agg(selected=('coordinate','size'),mean_abs_local=('attribution',lambda a:abs(a).mean()),mean_abs_singleton=('singleton',lambda a:abs(a).mean())).reset_index())
    metrics=[];ec=[];seeds=[];fp=[];t=registry();ds=native.dataset().events
    for q,z in t.iterrows():
        p=ds[ds.ts<z.time];u,v=z.source,z.destination
        freq=int((p.u==u).sum()+(p.i==v).sum())
        metrics.append(dict(query=q,split=z.split,activity=freq,panel=z.panel,history_batches=z.batch))
    md=pd.DataFrame(metrics);cut=md[md.split=='dev'].activity.median();md['activity_group']=np.where(md.activity>=cut,'high','low')
    table('structure',md);table('per_context',df.merge(md[['query','panel','activity_group']],on='query').groupby(['split','panel','activity_group','method']).worst.mean().reset_index())
    for split in ('test','reddit'):
        z=df[df.split==split].groupby(['query','method']).worst.mean().unstack()
        for m in ('greedy6','static','uncorrected','owen_search','relinearize'):
            x=(z[m]-z.anchored).to_numpy();pairs=x.reshape(-1,2).mean(1);lo,hi=ci(pairs)
            ec.append(dict(split=split,control=m,adjacent_link_blocks=len(pairs),lo=lo,hi=hi,mean=x.mean()))
    table('paired_adjacent_windows',pd.DataFrame(ec))
    for q in registry().query("split=='test'").index:
        path=ROOT/'runs/test'/f'{q}_11';a=np.load(path/'scores.npz');fit=a['refs'][0,a['columns']]
        for s in (29,47):
            b=np.load(ROOT/f'runs/test/{q}_{s}/scores.npz')
            for k in BUDGETS:
                aa=json.loads((path/'revision_lock.json').read_text())['selections'][str(('anchored',k))]
                bb=json.loads((ROOT/f'runs/test/{q}_{s}/revision_lock.json').read_text())['selections'][str(('anchored',k))]
                seeds.append(dict(query=q,seed=s,k=k,jaccard=len(set(aa)&set(bb))/len(set(aa)|set(bb))))
    table('between_model_stability',pd.DataFrame(seeds))
    for p in (ROOT/'runs/reddit').glob('*/native.json'):
        a=json.loads(p.read_text());fp.append(dict(query=p.parent.name,factual=a['parity'][0][-1],edited=max(v[-1] for v in a['parity']),fd_error=a['error'],setup=a['setup']))
    table('reddit_numeric',pd.DataFrame(fp))
    conf=json.loads((ROOT/'locks/freeze.json').read_text());parts={}
    for s in (11,29,47):
        _,ck=native.net_record(s);assert sha(ck['path'])==ck['sha256'];parts[str(s)]=ck
    write('locks/runtime_manifest.json',dict(weights=parts,torch=torch.__version__,numpy=np.__version__,host=__import__('platform').platform(),cpu_threads=torch.get_num_threads(),freeze_sha256=sha(ROOT/'locks/freeze.json'),reddit_adapter_change=dict(original=conf['source']['reddit_p.py'],current=sha(ROOT/'source/reddit_p.py'),reason='explicitly cast native float32 TGAT parameters and zero timestamps after float64 Wikipedia imports; original weights, cohorts and solver unchanged')))
if __name__=='__main__':run()
