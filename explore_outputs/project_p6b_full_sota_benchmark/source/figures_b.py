"""Render presentation figures from stored observations and native feature addresses."""
from analyze_b import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
FIG=D/'figures'
LABEL={'P6':'P6','P2':'P2','P4':'P4','ordinary':'Ordinary exchange','ig':'IG16','wrap_ig':'IG16 + search','gradient':'Gradient','wrap_gradient':'Gradient + search','author8':'Author Owen 8/192','wrap_author8':'Author Owen + search','midpoint':'Midpoint','ablation':'Singleton','wrap_ablation':'Singleton + search','mask':'Projected mask','forward':'Forward greedy','perm_guided':'Permutation-guided','perm4':'Owen approx. (4 paths)','kernel':'KernelSHAP160','structural':'Path count','recency':'Recency','random_top':'Random','IG3_exchange':'IG3 exchange'}
def lab(m):return LABEL.get(m,m.replace('wrap_','Search + '))
def main():
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'savefig.bbox':'tight','figure.dpi':130})
    df=pd.read_csv(T/'settings.csv');q=df[df.phase=='main'].copy();ds=['wiki','reddit'];dsname=['Wikipedia TGN','Reddit TGAT']
    def canv(title,n=2,height=4.4):
        fig,aa=plt.subplots(1,n,figsize=(10 if n==2 else 7,height),squeeze=False,layout='constrained');fig.suptitle(title,fontweight='bold',fontsize=14)
        if n==2:
            for a,nm in zip(aa[0],dsname):a.set_title(nm)
        return fig,list(aa[0])
    def put(fig,i):
        fig.savefig(FIG/f'{i:02}.png',dpi=180);fig.savefig(FIG/f'{i:02}.pdf');plt.close(fig)
    def series(i,title,col,x,methods):
        f,aa=canv(title)
        for ax,dataset in zip(aa,ds):
            for m in methods:
                sub=q[(q.dataset==dataset)&(q.method==m)].groupby(x)[col].mean()
                if len(sub):ax.plot(sub.index,sub,'o-',ms=4,label=lab(m))
            ax.set_xlabel('Retained raw features' if x=='k' else 'Eligible raw features');ax.set_ylabel('Mean logit effect' if col=='suppression' else 'Mean absolute logit error');ax.legend(fontsize=7)
        put(f,i)
    def bars(i,title,methods,col):
        f,aa=canv(title,height=max(4,len(methods)*.27+1))
        for ax,dataset in zip(aa,ds):
            v=q[q.dataset==dataset].groupby('method')[col].mean().reindex(methods).dropna().sort_values()
            ax.barh([lab(m) for m in v.index],v,color=['#b54b32' if m=='P6' else '#39798e' for m in v.index]);ax.invert_yaxis();ax.set_xlabel('Mean logit effect' if col=='suppression' else 'Mean absolute retained-logit error')
        put(f,i)
    bars(1,'Feature-credit rankings with frozen P6 as a selection reference',['P6']+[m for m in RANK if m!='author550'],'panel')
    bars(2,'Sparse feature selection on the common panel',[m for m in SEARCH if m not in ['backward','wrap_author550']],'panel')
    subset=['P6','P2','P4','wrap_author8','forward','mask']
    series(3,'Prediction preservation across feature budgets','panel','k',subset)
    series(4,'Transfer to eight withheld donor values','unseen','k',subset)
    series(5,'Signed suppression of the factual predicted class','suppression','k',subset)
    for i,col,title,xlab in [(6,'worlds','Fidelity and selection-world cost','Selection worlds, including differentiated rows'),(7,'total_s','Fidelity and total service cost','Seconds incl. shared preparation charged in full'),(17,'online_s','Sparse selection on the online quality–cost frontier','Context + selection + verification (s)')]:
        f,aa=canv(title)
        for ax,dataset in zip(aa,ds):
            gz=q[q.dataset==dataset];vv=gz.groupby('method').agg(panel=('panel','mean'),cost=(col,'mean'),n=('k','size'));vv=vv[vv.n==(384 if dataset=='wiki' else 128)]
            if i==17:vv=vv.loc[[m for m in vv.index if m in SEARCH]]
            ax.scatter(vv.cost,vv.panel,c=['#b54b32' if m=='P6' else '#39798e' for m in vv.index],s=23)
            for m,v in vv.iterrows():
                if m in ['P6','P2','P4','wrap_author8','forward','ig','ablation','random_top']:
                    ax.annotate(lab(m),(v.cost,v.panel),fontsize=7,xytext=(2,3),textcoords='offset points')
            if i==17:
                v=vv.sort_values(['cost','panel']);v=v[v.panel<v.panel.cummin().shift(1,fill_value=np.inf)];ax.step(v.cost,v.panel,where='post',color='#b54b32')
            ax.set_xscale('symlog',linthresh=1);ax.set_xlabel(xlab);ax.set_ylabel('Mean in-panel retention error')
        put(f,i)
    ex=pd.read_csv(T/'exact.csv');f,aa=canv('Owen credit error against exact eight-feature enumeration')
    for ax,dataset in zip(aa,ds):
        for m,v in ex[ex.dataset==dataset].groupby('method'):
            vv=v.groupby('budget').mae.agg(['mean','min','max']);ax.plot(vv.index,vv['mean'],'o-',label=m);ax.fill_between(vv.index,vv['min'].to_numpy(),vv['max'].to_numpy(),alpha=.15)
        ax.set_xscale('log');ax.set_yscale('log');ax.legend();ax.set_xlabel('Event orders or complete paths');ax.set_ylabel('Credit MAE')
    put(f,8)
    probes=pd.concat([pd.read_csv(x) for x in T.glob('probes_*.csv')]);f,aa=canv('Integrated Gradients numerical completeness')
    for ax,dataset in zip(aa,ds):
        for d,v in probes[(probes.dataset==dataset)&(probes.method=='IG')].groupby('d'):
            ax.plot(v.steps,v.completeness,'o-',label=f'd={d}')
        ax.set_yscale('symlog',linthresh=1e-9);ax.set_ylim(bottom=0);ax.set_xlabel('Gauss–Legendre integration nodes');ax.set_ylabel('Absolute completeness residual');ax.legend(fontsize=7)
    put(f,9)
    for i,m,title in [(10,'ablation','Exact singleton attribution'),(11,'forward','Exact forward greedy selection')]:
        f,aa=canv(title+' cost across widths')
        for ax,dataset in zip(aa,ds):
            for k,v in q[(q.method==m)&(q.dataset==dataset)].groupby('k'):
                z=v.groupby('d').worlds.mean();ax.plot(z.index,z,'o-',label=f'k={k}')
            ax.set_xlabel('Eligible features');ax.set_ylabel('Native selection worlds');ax.legend()
        put(f,i)
    series(12,'Effect of doubling the candidate width','panel','d',subset)
    f,aa=canv('Panel fidelity and withheld-reference transfer')
    for ax,dataset in zip(aa,ds):
        vv=q[(q.dataset==dataset)&q.method.isin(subset)].groupby('method')[['panel','unseen']].mean();vv.index=[lab(m) for m in vv.index];vv.plot.bar(ax=ax,rot=30,color=['#39798e','#d8175b']);ax.set_xlabel('');ax.set_ylabel('Mean absolute logit error')
    put(f,13)
    f,aa=canv('Paired in-panel difference by chronological link')
    for ax,dataset in zip(aa,ds):
        piv=q[q.dataset==dataset].pivot_table(index='query',columns='method',values='panel');vv=piv.P6-piv.wrap_author8;ax.bar(np.arange(len(vv)),vv,color=np.where(vv<0,'#39798e','#b54b32'));ax.axhline(0,color='black',lw=.6);ax.set_xlabel('Chronological link index');ax.set_ylabel('P6 − author Owen + search (logits)')
    put(f,14)
    f,(ax,)=canv('Wikipedia checkpoint variation',1);z=q[(q.dataset=='wiki')&q.method.isin(subset)].pivot_table(index='seed',columns='method',values='panel');z.columns=[lab(m) for m in z];z.plot.bar(ax=ax,rot=0);ax.set_ylabel('Mean panel retention error');ax.set_xlabel('Frozen seed');put(f,15)
    from matplotlib.colors import ListedColormap
    comp=pd.read_csv(T/'completion.csv').pivot(index='method',columns='dataset',values='status').reindex(columns=ds);f,(ax,)=canv('Coverage on the registered retrospective cohort',1,8)
    mat=comp.apply(lambda v:v.map({'FULL':2,'PARTIAL':1,'INFEASIBLE':0})).to_numpy();ax.imshow(mat,aspect='auto',cmap=ListedColormap(['#b9b8bc','#e3a85d','#39847b']),vmin=0,vmax=2);ax.grid(False);ax.set_xticks([0,1],dsname);ax.set_yticks(range(len(comp)),[lab(m) for m in comp.index],fontsize=7)
    for r in range(len(comp)):
        for j in range(2):ax.text(j,r,comp.iloc[r,j],ha='center',va='center',fontsize=6)
    put(f,16)
    row=q[(q.method=='P6')&(q.dataset=='wiki')&(q.k==8)&(q.d==1152)&(q.seed==11)].sort_values('query').iloc[0];folder=D/f'runs/main/wiki_{row["query"]:.0f}_11_1152/core'
    idx=read(folder/'selections.json')['P6.8'];u=np.load(folder/'native.npz');cols=u['cols'][idx];credits=np.load(folder/'scores.npz')['P6.8'][idx];addrs=list(zip(u['events'][cols//172],cols%172))
    f,(ax,)=canv(f'Historical features selected for Wikipedia link {int(row["query"])}',1)
    ax.barh([f'event {e} · coordinate {j}' for e,j in addrs],credits,color=np.where(credits>0,'#39798e','#b54b32'));ax.set_xlabel('Signed local first-order credit at fitting-mean replacement');put(f,18)
    case=dict(dataset='wiki',seed=11,query=int(row['query']),d=1152,k=8,addresses=[dict(event_id=int(e),feature_index=int(j),factual_value=float(u['x'][col]),reference_value=float(u['refs'][0,col]),signed_attribution=float(v)) for (e,j),col,v in zip(addrs,cols,credits)],factual_logit=float(u['y']),reference_ids=u['ids'][[0,1,2,*range(25,33)]].tolist(),keep=u['keep'][int(row['index'])].tolist(),remove=u['remove'][int(row['index'])].tolist());(D/'examples/historical.json').write_text(json.dumps(case,indent=2))
    f,aa=canv('Links where author-guided search transfers better than P6')
    for ax,dataset in zip(aa,ds):
        piv=q[q.dataset==dataset].pivot_table(index='query',values='unseen',columns='method')
        vv=(piv.P6-piv.wrap_author8).sort_values(ascending=False);vv=vv[vv>0].head(4)
        if len(vv):
            gz=piv.loc[vv.index,['P6','wrap_author8']];gz.columns=['P6','Owen + search'];gz.plot.bar(ax=ax,rot=20)
        ax.set_ylabel('Unseen mean retention error');ax.set_xlabel('Historical query ID')
        if len(vv):
            from show_explanation import explain
            chosen=int(vv.index[0]);pair=q[(q.dataset==dataset)&(q['query']==chosen)].pivot(index=['seed','d','k'],columns='method',values='unseen')
            seed,width,k=map(int,(pair.P6-pair.wrap_author8).idxmax())
            case={'selection_rule':'Illustrative after analysis. Largest link-average unseen loss to the comparator, then largest within-link setting loss.', 'P6':explain('main',dataset,chosen,seed,width,k,'P6'),'author_search':explain('main',dataset,chosen,seed,width,k,'wrap_author8')}
            (D/f'examples/transfer_failure_{dataset}.json').write_text(json.dumps(case,indent=2))
    put(f,19)
    f,aa=canv('Frozen P6 and objective-matched author-Owen search')
    for ax,dataset in zip(aa,ds):
        vv=q[(q.dataset==dataset)&(q.method.isin(['P6','wrap_author8','P2']))].groupby('method')[['panel','unseen']].mean().T;vv.columns=[lab(m) for m in vv];vv.index=['In panel','Unseen'];vv.plot.bar(ax=ax,rot=0);ax.set_ylabel('Mean absolute logit error')
    put(f,20)
if __name__=='__main__':main()
