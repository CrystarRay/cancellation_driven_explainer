"""Rebuild vector graphics from audited per-method and per-query results."""
from data import *
import matplotlib.pyplot as plt
import shutil
T=ROOT/'tables';F=ROOT/'figures';prior=ROOT/'archive/verified_prior'
cells=[(d,m) for d in ('wiki','reddit','uci') for m in ('TGN','TGAT')]
names={'wiki':'Wikipedia','reddit':'Reddit','uci':'UCI'}
label=lambda c:names[c[0]]+' '+c[1]
colors=['#007d76','#243f56','#bd661e','#8798aa','#91376d'];primary=['P6','gradient_search','P2']
labels={'gradient_search':'Gradient + search','ig_search':'IG + search','ablation':'Singleton','ablation_search':'Singleton + search','owen':'Owen','owen_search':'Owen + search','forward':'Forward greedy','mask':'Mask','permutation_search':'1-path + search','permutation':'1-path Owen','ig':'IG16','gradient':'Gradient','midpoint':'Midpoint','random':'Random','recency':'Recency','structure':'Appearances','P6':'P6','P2':'P2','P4':'P4','backward':'Backward greedy','forward_complete':'Forward (extended)','owen_complete':'Owen (extended)','owen_complete_search':'Owen + search (extended)','forward_high':'Forward (high cap)','owen_high':'Owen (high cap)','owen_high_search':'Owen + search (high cap)'}
def fmt(m):return labels.get(m,m)
def readtab(x):return pd.read_csv(T/(x+'.csv'))
def scope(z,c):return z[(z.dataset==c[0])&(z.model==c[1])]
def save(f,name):
    f.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.09);plt.close(f)
def facets(title,cset=cells):
    f,aa=plt.subplots(1 if len(cset)<=2 else 2,(len(cset)+1)//2 if len(cset)>2 else len(cset),figsize=(8.8,4.75 if len(cset)>2 else 2.8),layout='constrained');f.suptitle(title,ha='left',x=.01,weight='bold',fontsize=13)
    ax=np.array(aa).ravel()
    for a,c in zip(ax,cset):a.set_title(label(c),loc='left',fontsize=10);a.grid(axis='y',alpha=.2)
    return f,ax
def graph():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':colors[1],'text.color':colors[1],'axes.axisbelow':True,'pdf.fonttype':42})
    p=readtab('performance');paired=readtab('paired');qual=readtab('predictors');data=readtab('measurements');attempts=readtab('attempts')
    f,a=plt.subplots(figsize=(8.8,2.4));a.axis('off')
    for i,d in enumerate(names):
        for j,m in enumerate(['TGN','TGAT']):
            c=(d,m);r=scope(p,c).query("method=='P6'").iloc[0]
            a.text(.21+.31*i,.67-.34*j,f'{names[d]} {m}\n{int(r.links)} links · {int(r.settings)} settings',ha='center',va='center',bbox=dict(facecolor='#e3f3ef' if d!='uci' else '#f9e6d3',edgecolor='none',pad=8))
    a.set_title('Four released-feature settings and two derived-channel settings',loc='left',weight='bold');save(f,'01_matrix')
    f,a=plt.subplots(figsize=(9,2.6));a.axis('off')
    for i,(m,parts) in enumerate([('TGN',['Earlier event input','Last message → GRU','Memory + attention','Link logit']),('TGAT',['Earlier event input','Two-hop neighbors','Time + attention','Link logit'])]):
        y=.64-.38*i;a.text(0,y,m,weight='bold')
        for j,t in enumerate(parts):
            x=.18+.23*j;a.text(x,y,t,va='center',ha='center',bbox=dict(facecolor='#e8f3f1',edgecolor='none',pad=5))
            if j<3:a.annotate('',(x+.155,y),(x+.09,y),arrowprops=dict(arrowstyle='->',color=colors[1]))
    a.set_title('How a historical replacement reaches the decoder  ·  conceptual',weight='bold',loc='left');save(f,'02_architecture')
    for old,new in [('01_pipeline','03_pipeline'),('02_reference_gradient','04_gradient'),('08_ablation','17_ablation')]:shutil.copyfile(prior/'figures'/(old+'.pdf'),F/(new+'.pdf'))
    curves=[]
    for file in (ROOT/'runs/low').glob('*/traces.json'):
        ds,m,sd,q,d=file.parent.name.split('_');tr=json.loads(file.read_text())['P6.8'];best=np.inf
        for s in range(3):
            vals=[v['error'] for v in tr if v['stage']==s];best=min([best]+vals);curves.append(dict(dataset=ds,model=m,stage=s,loss=best))
    f,aa=facets('Measured retention through the two exchange rounds · k = 8')
    for a,c in zip(aa,cells):
        u=scope(pd.DataFrame(curves),c).groupby('stage').loss.mean();a.plot(u.index,u,'o-',color=colors[0]);a.set_xticks(range(3),['Start','1','2']);a.set_ylabel('Incumbent error')
    save(f,'05_search')
    f,a=plt.subplots(figsize=(8.2,3),layout='constrained')
    for j,field in enumerate(['auc','ap']):
        for i,c in enumerate(cells):
            y=np.asarray(scope(qual,c)[field]);a.scatter(np.full(len(y),i+(j-.5)*.21),y,marker=['o','s'][j],s=27,color=colors[j],label=field.upper() if i==0 else None)
    a.set_xticks(range(6),[label(c).replace(' ','\n') for c in cells]);a.set_ylim(.5,1.01);a.legend(ncol=2);a.set_title('Held-out link prediction · points are frozen checkpoints',loc='left',weight='bold');save(f,'06_predictors')
    for num,title,cc,methods in [('07_raw','Sparse sufficiency on released interaction channels',cells[:4],['P6','gradient_search','P2','P4','ig','ablation']),('12_uci','CollegeMsg · past-only channel replacement',cells[-2:],['P6','gradient_search','P2','P4','ig','ablation'])]:
        f,aa=facets(title,cc)
        for a,c in zip(aa,cc):
            u=scope(p,c).set_index('method').loc[methods];a.barh([fmt(m) for m in u.index],u.panel,color=[colors[0]]+[colors[3]]*(len(u)-1));a.invert_yaxis();a.set_xlabel('Mean panel error')
        save(f,num)
    for field,table,num in [('k','per_k','08_feature_budget'),('d','per_width','09_candidate_width')]:
        f,aa=facets('Retention by '+('selected features' if field=='k' else 'eligible coordinates'))
        for i,(a,c) in enumerate(zip(aa,cells)):
            for j,m in enumerate(primary):
                u=scope(readtab(table),c).query('method==@m');a.plot(u[field].astype(str),u.panel,'o-',color=colors[j],label=fmt(m),markersize=3);a.set_ylabel('Mean panel error')
            if i==0:a.legend(fontsize=6)
        save(f,num)
    cross=readtab('architecture_contrasts');f,a=plt.subplots(figsize=(7,2.5),layout='constrained')
    for j,m in enumerate(['tgn_gain','tgat_gain']):a.bar(np.arange(3)+.3*j,100*cross[m],width=.28,label=m[:m.index('_')].upper(),color=colors[j])
    a.axhline(0,color='#666',lw=.8);a.set_xticks(np.arange(3)+.15,[names[x] for x in cross.dataset]);a.set_ylabel('Error reduction vs gradient search (%)');a.legend();save(f,'10_model_gain')
    f,aa=facets('Fresh paired comparisons · lower favors P6')
    for a,c in zip(aa,cells):
        u=scope(paired,c).query("baseline=='gradient_search' and metric=='panel'").iloc[0]
        a.axvline(0,color='#888',ls='--');a.errorbar(u.difference,0,xerr=[[u.difference-u.lo],[u.hi-u.difference]],fmt='o',color=colors[0],capsize=5);a.set_xlabel('Paired logit-error difference');a.set_yticks([])
    save(f,'11_paired')
    for num,fields,title in [('13_reference',['panel','unseen','tail'],'Reference transfer · eight withheld donors'),('14_suppression',['suppression','absolute'],'Removal · signed suppression and absolute movement')]:
        f,aa=facets(title)
        for i,(a,c) in enumerate(zip(aa,cells)):
            u=scope(p,c).set_index('method').loc[primary];x=np.arange(3)
            for j,field in enumerate(fields):a.bar(x+j*.23,u[field],width=.22,color=colors[j],label=field)
            a.axhline(0,lw=.5,color='#444');a.set_xticks(x+.18,['P6','Grad+S','P2']);a.set_ylabel('Logits')
            if i==0:a.legend(fontsize=6)
        save(f,num)
    f,aa=facets('Fidelity and measured online cost · complete-coverage methods')
    fr=readtab('frontier')
    for a,c in zip(aa,cells):
        u=scope(fr,c);a.scatter(u.online_s,u.panel,s=13,color=colors[3]);v=u[u.nondominated].sort_values('online_s');a.plot(v.online_s,v.panel,lw=.9,color=colors[1]);v=u[u.method=='P6'];a.scatter(v.online_s,v.panel,color=colors[0],s=38,marker='D');a.set_xscale('log');a.set_xlabel('Context + selection + verification (s)');a.set_ylabel('Panel error')
    save(f,'15_runtime')
    f,aa=facets('Acquisition cost · high-cap reference runs on two links')
    for a,c in zip(aa,cells):
        u=scope(attempts,c).query("phase=='high'")
        for j,m in enumerate(['owen_high','forward_high']):
            v=u[u.method==m].groupby('d').worlds.mean();a.plot(v.index.astype(str),v,'o-',color=colors[j],label=fmt(m));a.set_ylabel('Native selection worlds')
        a.ticklabel_format(style='sci',axis='y',scilimits=(0,3))
        if c==cells[0]:a.legend(fontsize=6)
    save(f,'16_high_cost')
    ex=json.loads((T/'example_wiki_TGN_11.json').read_text());ss=ex['selected_features'];f,a=plt.subplots(figsize=(7,3),layout='constrained');a.barh([f"e{v['event_id']} / {v['feature_index']}" for v in ss],[v['signed_attribution'] for v in ss],color=colors[0]);a.axvline(0,color=colors[1],lw=.6);a.set_xlabel('Reference-local signed credit (logits)');a.set_title(f"Wikipedia TGN · link {ex['query']} · seed 11 · 8 of 1,152",loc='left');save(f,'18_example')
    z=data[(data.method.isin(['P6','P2']))&(data.dataset=='reddit')&(data.model=='TGAT')].pivot(index=['query','d','k'],columns='method',values='unseen')
    case=(z.P6-z.P2).idxmax();source=ROOT/'runs/low'/f'reddit_TGAT_0_{case[0]}_{case[1]}';m=pd.read_csv(source/'metrics.csv');f,a=plt.subplots(figsize=(7.3,2.8),layout='constrained')
    with np.load(source/'native.npz') as n:
        for j,method in enumerate(['P6','P2']):
            ix=m[(m.method==method)&(m.k==case[2])]['index'].item();a.plot(range(1,9),abs(n['keep'][ix,3:]-n['y']),'o-',color=colors[j],label=method)
    a.set_xlabel('Withheld donor');a.set_ylabel('Retained-logit error');a.legend();a.set_title(f'Reddit TGAT link {case[0]} · largest P6 unseen loss vs P2 · d={case[1]}, k={case[2]}',fontsize=10,loc='left');save(f,'19_failure')
    dump(T/'failure_case.json',dict(query=case[0],d=case[1],k=case[2],dataset='reddit',model='TGAT',unseen=z.loc[case].to_dict()))
    f,a=plt.subplots(figsize=(7.5,3.4),layout='constrained')
    for j,metric in enumerate(['panel','unseen']):
        u=paired.query("baseline=='gradient_search' and metric==@metric").set_index(['dataset','model']).loc[cells]
        a.barh(np.arange(6)+j*.32,100*(1-u.p6/u.other),height=.3,color=colors[j],label=metric)
    a.set_yticks(np.arange(6)+.16,[label(c) for c in cells]);a.invert_yaxis();a.axvline(0,color='#555',lw=.8);a.set_xlabel('Reduction vs gradient + search (% of comparator error)');a.legend();save(f,'20_summary')
if __name__=='__main__':graph()
