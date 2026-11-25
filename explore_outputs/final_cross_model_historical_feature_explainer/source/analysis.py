"""Derive tables from the per-world verification ledger. No prediction code required."""
from data import *
from itertools import combinations
ID=['dataset','model','query','seed','d','k'];cell=['dataset','model']
measure=['panel','worst','unseen','tail','suppression','absolute','worlds','differentiated','back','verify_worlds','select_s','context_s','warm_s','online_s','peak_kib']
def save(name,df):df.to_csv(ROOT/f'tables/{name}.csv',index=False)
def interval(a,seed=684):
    rng=np.random.default_rng(seed);a=np.array(a,dtype=float)
    if len(a)<2:return np.nan,np.nan
    return tuple(np.quantile(a[rng.integers(len(a),size=(12000,len(a)))].mean(1),[.025,.975]))
def compare(df):
    rows=[];p=df[df.method=='P6'];metrics=['panel','unseen','suppression','online_s']
    for (ds,arch,m),t in df.groupby(cell+['method']):
        if m=='P6':continue
        z=t.merge(p,on=ID,suffixes=('_other','_p6'),validate='one_to_one')
        for metric in metrics:
            z['diff']=z[metric+'_p6']-z[metric+'_other'];by=z.groupby(['window_p6','query']).agg(diff=('diff','mean'),p=(metric+'_p6','mean'),o=(metric+'_other','mean')).reset_index()
            delta=by['diff'];lo,hi=interval(delta);bl,bh=interval(by.groupby(by.window_p6//4)['diff'].mean())
            sign=-1 if metric=='suppression' else 1
            verdict='Inconclusive'
            # Two-link costs, missing cases and a single chronological block are descriptive only.
            if len(by)>=12 and np.isfinite(bl):
                if max(hi*sign,lo*sign,bh*sign,bl*sign)<0:verdict='Supported win'
                if min(hi*sign,lo*sign,bh*sign,bl*sign)>0:verdict='Supported loss'
            elif (delta.mean()*sign)<0:verdict='Descriptive win'
            else:verdict='Descriptive loss'
            rows.append(dict(dataset=ds,model=arch,baseline=m,metric=metric,links=len(by),settings=len(z),p6=by.p.mean(),other=by.o.mean(),difference=delta.mean(),median_difference=delta.median(),lo=lo,hi=hi,block_lo=bl,block_hi=bh,win_rate=(sign*delta<0).mean(),relative_gain=(by.o.mean()-by.p.mean())/by.o.mean() if metric=='panel' and by.o.mean()>0 else np.nan,status=verdict))
    return pd.DataFrame(rows)
def run():
    frames=[];attempt=[];stability=[];kstab=[];ov=[];targets=[];sources={};qdata=[];service=[];svmap={}
    for f in sorted((ROOT/'tables').glob('quality_*.json')):
        q=json.loads(f.read_text());v=q['test'];qdata.append(dict(dataset=q['dataset'],model=q['arch'],seed=q['seed'],auc=v['auc'],ap=v['ap'],accuracy=v['accuracy'],median_logit=v['score_q'][2],sha=q['sha'],path=q['path'],prep_s=q['prep_s']))
    save('predictors',pd.DataFrame(qdata))
    for f in sorted((ROOT/'tables').glob('service_*.json')):
        ds,arch,seed=f.stem.split('_')[1:];q=json.loads(f.read_text());svmap[ds,arch,int(seed)]=q
        service.append(dict(dataset=ds,model=arch,seed=seed,host_initialization=q['initialization_s'],cold_host_to_first=q['cold_to_first'],amortized_four=q['per_query_amortized'],warm_mean=np.mean([v['total_online_s'] for v in q['measurements'][1:]]),peak_mib=max(v['process_peak_kib'] for v in q['measurements'])/1024))
    save('service',pd.DataFrame(service))
    for phase in ['low','singleton','expanded','high','completion']:
        for done in sorted((ROOT/'runs'/phase).glob('*/completed.json')):
            f=done.parent;t=pd.read_csv(f/'metrics.csv');ds,arch,se,q,d=f.name.split('_');info=dict(dataset=ds,model=arch,seed=int(se),query=int(q),d=int(d),phase=phase)
            for v in json.loads((f/'attempts.json').read_text()):
                if v['method']=='panel_stability':stability.append({**info,**v});continue
                attempt.append({**info,**v})
            # Verify mean/tail, orientations, original addresses and exact-k, for every recorded output.
            with np.load(f/'native.npz') as a:
                sel=json.loads((f/'selections.json').read_text());cols=a['cols'];events=a['events'];y=float(a['y'])
                assert len(np.unique(cols))==len(cols)==int(d) and len(set(events))==len(events)
                assert all(np.max(v)<int(d) and min(v)>=0 and len(set(v))==len(v)==int(key.split('.')[-1]) for key,v in sel.items())
                err=abs(a['keep'][t['index']]-y);rem=(1 if y>=0 else -1)*(y-a['remove'][t['index']]); 
                for field,actual in [('panel',err[:,:3].mean(1)),('worst',err[:,:3].max(1)),('unseen',err[:,3:].mean(1)),('tail',np.sort(err[:,3:])[:,-2:].mean(1)),('absolute',abs(rem[:,:3]).mean(1)),('suppression',rem[:,:3].mean(1))]:
                    np.testing.assert_allclose(t[field],actual,rtol=1e-10,atol=1e-12)
                if phase=='low':
                    refs=a['refs'][:,cols];assert len({v.tobytes() for v in refs})==33
                    for k1,k2 in [(4,8),(8,16),(16,32)]:
                        if f'P6.{k2}' not in sel:continue
                        a1,a2=set(sel[f'P6.{k1}']),set(sel[f'P6.{k2}']);kstab.append({**info,'k1':k1,'k2':k2,'fraction_smaller_retained':len(a1&a2)/k1})
            t['stage']=phase;frames.append(t)
    z=pd.concat(frames,ignore_index=True);assert not z.duplicated(ID+['method']).any()
    save('measurements',z);save('attempts',pd.DataFrame(attempt));save('donor_stability',pd.DataFrame(stability));save('budget_stability',pd.DataFrame(kstab))
    for name,extra in [('performance',[]),('per_width',['d']),('per_k',['k']),('per_seed',['seed']),('per_link',['query']),('by_width_budget',['d','k'])]:
        a=z.groupby(cell+['method']+extra);tab=a[measure].mean().join(a['query'].nunique().rename('links')).join(a.size().rename('settings')).join(a.panel.median().rename('median_panel')).reset_index()
        save(name,tab)
    p=compare(z);save('paired',p)
    perf=pd.read_csv(ROOT/'tables/performance.csv')
    # Quality-cost comparisons only across methods with the same complete cohort within the cell.
    front=[];ladder=[]
    for key,t in perf.groupby(cell):
        t=t[t.settings==t[t.method=='P6'].settings.iloc[0]].copy()
        for _,v in t.iterrows():
            dominated=(t.panel<=v.panel)&(t.online_s<=v.online_s)&((t.panel<v.panel)|(t.online_s<v.online_s))
            front.append({**dict(zip(cell,key)), 'method':v.method,'panel':v.panel,'online_s':v.online_s,'nondominated':not dominated.any()})
    for key,t in z.groupby(cell+['method','d','k']):
        for budget in [16,32,64,128,512,2048]:
            admitted=t[t.worlds<=budget];ladder.append({**dict(zip(cell+['method','d','k'],key)),'ceiling':budget,'settings':len(admitted),'links':admitted['query'].nunique(),'panel':admitted.panel.mean(),'online_s':admitted.online_s.mean(),'back':admitted.back.mean()})
    save('frontier',pd.DataFrame(front));save('ladder',pd.DataFrame(ladder))
    cross=[]
    m=z[z.method.isin(['P6','gradient_search'])].groupby(['dataset','model','query','window','method']).panel.mean().unstack('method').reset_index()
    for ds,g in m.groupby('dataset'):
        gg=g.pivot(index=['window','query'],columns='model',values=['P6','gradient_search']);rng=np.random.default_rng(674);ix=rng.integers(len(gg),size=(12000,len(gg)))
        def gain(model):
            a=gg['P6',model].to_numpy();b=gg['gradient_search',model].to_numpy();return 1-a.mean()/b.mean(),1-a[ix].mean(1)/b[ix].mean(1)
        a,av=gain('TGN');b,bv=gain('TGAT');lo,hi=np.quantile(av-bv,[.025,.975]);cross.append(dict(dataset=ds,links=len(gg),tgn_gain=a,tgat_gain=b,difference=a-b,lo=lo,hi=hi))
    save('architecture_contrasts',pd.DataFrame(cross))
    print(z.groupby(['dataset','model']).size(),len(z),'method runs checked')
if __name__=='__main__':run()
