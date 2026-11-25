"""All quantitative panels are built from individual native measurements."""
from analysis_p import *
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
out=ROOT/'figures'
plt.rcParams.update({'figure.figsize':(7.4,4.2),'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'savefig.bbox':'tight','pdf.fonttype':42})
def save(n,title,y=None,x=None):
    ax=plt.gca();ax.set_title(title,loc='left',fontsize=12,weight='bold',pad=12)
    if x:ax.set_xlabel(x)
    if y:ax.set_ylabel(y)
    plt.tight_layout();plt.savefig(out/(n+'.pdf'));plt.savefig(out/(n+'.png'),dpi=180);plt.close()
def concept(n,title,lines):
    fig,ax=plt.subplots(figsize=(8,3.8));ax.axis('off')
    for i,(h,b) in enumerate(lines):
        ax.text(.005,.91-i*.20,h,color='#174c62',weight='bold',transform=ax.transAxes)
        ax.text(.32,.91-i*.20,b,transform=ax.transAxes,fontsize=10)
    save(n,title)
def cat(prefix):
    return pd.concat([pd.read_csv(p) for p in (ROOT/'tables').glob(prefix+'_*.csv')])
def main():
    read=lambda s:pd.read_csv(ROOT/f'tables/{s}.csv')
    df=read('all_results');w=df[df.split=='test'];m=w.groupby('method').mean(numeric_only=True);names=['gradient_rank','owen_rank','ig_rank','singletons_rank','greedy6','anchored'];lab=['Gradient','Temporal Owen','IG16','Ablation','Greedy portfolio','Measured-residual swaps'];colors=['#39656f','#ab693b','#79768c','#949264','#7c5b68','#146d60']
    concept('01_taxonomy','Explanation objects in the audited methods • conceptual',[
        ('Raw feature credit','Temporal Owen • IG • flat KernelSHAP • singleton replacement'),('Event credit','MemExplainer • event Shapley'),('Intermediate flow','NRM • event-induced computation and pooled relevance'),('Intervention search','Counterfactual edges • fixed-size sufficient feature subsets')])
    plt.barh(lab,m.loc[names,'worst'],color=colors);save('02_fidelity','Wikipedia confirmation • three-reference retention',x='Mean worst-reference absolute logit error')
    for method,l,c in zip(names,lab,colors):
        v=w[w.method==method].groupby('k').worst.mean();plt.plot(v.index,v,'o-',label=l,color=c)
    plt.legend(fontsize=8,ncol=2);save('03_budget','Wikipedia • same 64 eligible event-feature addresses','Mean worst-reference error','Retained coordinates')
    disc=cat('discovery');v=disc[(disc.ref==0)&disc.method.isin(['owen','greedy_keep','exact_keep'])].groupby(['query','method']).keep.mean().unstack()
    v.plot.bar();plt.xticks(rotation=0);save('04_credit_to_subset','Exact eight-coordinate games • development','Mean retention error','Target event ID')
    pair=cat('interaction');v=pair.groupby('scope')[['observed','shapley','sampled']].agg(lambda a:abs(a).mean())
    v.plot.bar();plt.yscale('log');plt.xticks(rotation=0);save('05_interaction','Development • exact pair effects across five references','Mean absolute interaction (log scale)','Location of pair')
    donors=read('donors');z=donors.groupby('category').agg(selected=('event','size'),eligible=('eligible','sum'));z.plot.bar();plt.yscale('log');plt.xticks(rotation=0);save('06_coverage','Structural enrollment • eligible counts across target × requested stratum','Count (log scale)','Historical pathway')
    v=read('stability').groupby('reference').jaccard.mean()
    plt.bar(['First donor','Last donor','Middle donor','Zero','Nearest donor'],v,color='#39656f');save('07_stability','Development • gradient-ranked features relative to fitting mean','Mean Jaccard overlap')
    v=cat('scaling')
    for q,t in v.groupby('query'):
        a=t.groupby('n').seconds.mean();plt.plot(a.index,a.values,'o-',label=str(q))
    plt.legend(title='Development query',ncol=2,fontsize=8);save('08_scaling','Cached native singleton verification','Elapsed seconds','Eligible feature coordinates')
    for method,l,c in zip(names+['relinearize','owen_search'],lab+['Re-gradient','Owen + search'],colors+['#554ba0','#a65b43']):
        z=m.loc[method];plt.scatter(z.seconds+z.verify_s,z.worst,color=c,label=l,s=62)
    plt.xscale('log');plt.legend(fontsize=8,ncol=2);save('09_cost','Wikipedia • warm costs include final verification','Worst-reference error','Seconds per feature budget (log scale)')
    concept('10_algorithm','Six-mask measured-residual exchange • conceptual',[('Inputs','Two chronological donors, eligible raw features, three replacements'),('Differentiate','One full-path factual gradient; three reference logits'),('Initialize','Verify magnitude and signed-surrogate subsets under all replacements'),('Refine','Anchor on measured residuals; twice test two one-for-one exchanges'),('Return','Historical addresses and signed slopes; verify removal and retention')])
    for method,l,c in zip(['anchored','owen_rank','owen_search'],['Measured-residual swaps','Owen ranking','Owen + signed search'],colors):
        a=w[w.method==method].groupby('query').worst.mean();plt.plot(range(1,len(a)+1),a,'o-',label=l,color=c)
    plt.yscale('symlog',linthresh=1e-5);plt.legend(fontsize=8);save('11_temporal_owen','Paired Wikipedia targets in chronological order','Retention error (symmetric log axis)','Held-out query index')
    v=read('prefix');v=v[v.split!='dev']
    for key,g in v.groupby('split'):
        a=g.groupby('masks').worst.mean();plt.plot(a.index,a,'o-',label=('Wikipedia' if key=='test' else 'Reddit'))
    plt.legend();save('12_ablation','Fixed incumbent and two rounds of verified exchanges','Mean worst-reference error','Cumulative candidate masks')
    s=read('paired');s=s[(s.split!='dev')&(s.method.isin(['greedy6','uncorrected','relinearize','owen_search']))]
    for i,(n,g) in enumerate(s.groupby('split')):
        g=g.sort_values('method');plt.errorbar(np.arange(len(g))+(i-.5)*.12,g.mean_gain,yerr=[g.mean_gain-g.low,g.high-g.mean_gain],fmt='o',capsize=3,label={'reddit':'Reddit TGAT','test':'Wikipedia TGN'}[n]);plt.xticks(np.arange(len(g)),['Greedy pool','Owen search','Re-gradient','No correction'])
    plt.axhline(0,color='#888',lw=1);plt.legend(fontsize=8);save('13_generalization','Independent datasets • paired target bootstrap intervals','Competitor error less anchored error')
    a=json.loads(next(sorted((ROOT/'traces').glob('api_wikipedia_*.json')).__iter__()).read_text());features=a['selected_features']
    plt.barh([f"{f['event_id']} / {f['feature_index']}" for f in features],[f['signed_attribution'] for f in features],color=colors[0]);plt.axvline(0,color='black',lw=.6)
    save('14_example',f"Historical subset for Wikipedia query {a['query_id']}",x='Signed singleton linear estimate at the fitting mean')
    g=df[(df.split=='reddit') & (df['method']=='anchored')].groupby('query')[['worst','unseen']].mean()
    g.rename(columns={'worst':'Registered worst','unseen':'Fourth donor'}).plot.bar(color=[colors[0],colors[1]]);plt.xticks(rotation=30);save('15_failure','Reddit • transfer to a fourth empirical reference','Mean retained logit error','Target event ID')
if __name__=='__main__':main()
