"""Render the eight publication figures using the tables built by extract.py."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator,ScalarFormatter
from matplotlib.colors import ListedColormap
import pandas as pd
import numpy as np
from PIL import Image,ImageOps,ImageDraw

OUT=Path(__file__).resolve().parent
def read(name):return pd.read_csv(OUT/'data'/f'{name}.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#82909a','axes.linewidth':.7,'xtick.color':'#354555','ytick.color':'#354555','text.color':'#172e3d','axes.labelcolor':'#263d4c','axes.unicode_minus':True,'pdf.fonttype':42,'savefig.facecolor':'white'})
# Plain Matplotlib axes, modeled on the supplied line-chart example.
plt.rcParams.update({'font.size':11,'axes.titleweight':'normal','axes.edgecolor':'#333333',
                     'axes.spines.top':True,'axes.spines.right':True,'axes.linewidth':.85,
                     'xtick.color':'#222222','ytick.color':'#222222','text.color':'#151515',
                     'axes.labelcolor':'#151515','axes.titlesize':13,'legend.frameon':False})
raw=[('wiki','TGN'),('wiki','TGAT'),('reddit','TGN'),('reddit','TGAT')]
settings=raw+[('uci','TGN'),('uci','TGAT')]
dsname={'wiki':'Wikipedia','reddit':'Reddit','uci':'UCI Messages'}
def name(ds,model):return f'{dsname[ds]} · {model}'
subset=['P6','P2','P4','gradient_search','ig_search','owen_complete_search','ablation_search','permutation_search','mask']
rank=['gradient','midpoint','ig','owen_complete','ablation','permutation','random','recency','structure']
lines=['P6','gradient_search','ig_search','owen_complete_search']
labels=dict(P6='ReLoSwap',P2='P2',P4='P4',gradient_search='Gradient + search',ig_search='IG + search',owen_complete_search='Owen + search',ablation_search='Singleton + search',permutation_search='One-path + search',mask='Feature mask',gradient='Gradient',midpoint='Midpoint',ig='IG',owen_complete='Owen',ablation='Singleton',permutation='One-path',random='Random',recency='Recency',structure='Structure',forward='Forward greedy',backward='Backward greedy',forward_high='Forward greedy',forward_complete='Forward greedy',owen='Owen',owen_search='Owen + search')
short={'gradient_search':'Grad + S','ig_search':'IG + S','owen_complete_search':'Owen + S','ablation_search':'Singleton + S','permutation_search':'One-path + S'}
colors=dict(zip(subset+rank,['#087565','#75718d','#97804f','#3469aa','#c36519','#95457c','#588644','#788d9e','#85694c','#5382aa','#8895a8','#c48241','#a96f92','#78a071','#93a3af','#a1a4a5','#88999c','#6c7882']))
colors.update(forward='#65469d',backward='#a13c46',owen_search=colors['owen_complete_search'],owen=colors['owen_complete'],forward_complete='#65469d')
colors.update(P6='#d55e00',gradient_search='#0072b2',ig_search='#009e73',
              owen_complete_search='#cc79a7',owen_search='#cc79a7')
marks=dict.fromkeys(lines,'o')
def grid(ax,axis='y'):
    ax.set_axisbelow(True);ax.grid(axis=axis,color='#e5e5e5',lw=.7)
def head(fig,title):
    fig.suptitle(title,fontsize=16,weight='normal',y=.975)
def save(fig,n):
    fig.savefig(OUT/f'figure_{n:02}.pdf')
    fig.savefig(OUT/f'figure_{n:02}.png',dpi=320)
    plt.close(fig)
def legend(fig,handles,cols,y=.08):
    fig.legend(handles=handles,ncol=cols,loc='lower center',bbox_to_anchor=(.5,y),frameon=False,handlelength=1.8,columnspacing=1.5,fontsize=10)
def curves_handles():
    return [Line2D([],[],color=colors[m],marker=marks[m],label=labels[m],lw=2) for m in lines]

# 1: Match P6 again on the limited forward-greedy sample.
means=read('means');greedy=read('matched_greedy')
fig,axes=plt.subplots(2,3,figsize=(13.5,7.3),gridspec_kw={'width_ratios':[4.3,4.3,1.6]})
head(fig,'Mean in-panel retention error')
fig.subplots_adjust(left=.075,right=.98,top=.88,bottom=.16,hspace=.75,wspace=.25)
for row,ds in enumerate(('wiki','reddit')):
    for col,methods in enumerate([subset,rank,['P6','forward']]):
        ax=axes[row,col];x=np.arange(len(methods))
        for j,model in enumerate(['TGN','TGAT']):
            if col==2:
                g=greedy.query('dataset==@ds and model==@model'); vals=g[['panel_p6','panel_greedy']].mean().values
            else:vals=means.query('dataset==@ds and model==@model').set_index('method').loc[methods,'panel'].values
            ax.bar(x+(j-.5)*.40,vals,.38,color=[colors[m] for m in methods],alpha=[1,.57][j],hatch=['','////'][j],edgecolor='#263b44',linewidth=.45)
        ax.set_title([f'{dsname[ds]}  /  Subset search','Attribution rankings & controls','Matched greedy (2 links)'][col],loc='center',fontsize=12)
        ax.set_xticks(x,[short.get(m,labels[m]) for m in methods],rotation=32,ha='right',fontsize=9)
        ax.tick_params(axis='x',length=0,pad=3)
        if col==0:ax.set_ylabel('Retention error (logits)')
        ax.set_ylim(bottom=0);grid(ax);ax.yaxis.set_major_locator(MaxNLocator(4))
legend(fig,[Patch(fc='#687e88',ec='#263b44',label='TGN'),Patch(fc='#c8d3d7',ec='#263b44',hatch='////',label='TGAT')],2,.015)
save(fig,1)

# Line charts share the simple visual grammar of the supplied example.
curve=read('curve_intervals')
panels=OUT/'single_panels'
panels.mkdir(exist_ok=True)
def draw_curve(ax,ds,model,field,show_legend):
    data=curve.query('dataset==@ds and model==@model and axis==@field')
    for m in lines[1:]+lines[:1]:
        g=data[data.method==m].sort_values('value')
        x=g.value.to_numpy()
        y=g['mean'].to_numpy()
        ax.fill_between(x,g.lo.to_numpy(),g.hi.to_numpy(),color=colors[m],alpha=.085,lw=0)
        ax.plot(x,y,'-o',color=colors[m],lw=2.2 if m=='P6' else 1.7,ms=4.6,label=labels[m])
    ax.set_xticks(x)
    ax.set_xlim(x[0]-.025*(x[-1]-x[0]),x[-1]+.025*(x[-1]-x[0]))
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel('Retained features (k)' if field=='k' else 'Candidate features (d)')
    ax.set_ylabel('Mean retention error (logits)')
    ax.set_title(name(ds,model))
    grid(ax,'both')
    if show_legend:
        ax.legend(loc='upper right' if field=='k' else 'upper left',fontsize=10,
                  handlelength=1.6,handletextpad=.45,labelspacing=.36)

for number,field,tab,title in [(2,'k','by_k','Retention error by feature budget'),
                               (5,'d','by_width','Retention error by candidate width')]:
    ref=read(tab)
    aligned=curve[curve.axis==field].merge(ref,left_on=['dataset','model','method','value'],
            right_on=['dataset','model','method',field],validate='one_to_one')
    assert len(aligned)==64
    np.testing.assert_allclose(aligned['mean'],aligned.panel,atol=1e-12,rtol=0)
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.5),layout='constrained')
    fig.suptitle(title,fontsize=16)
    for i,((ds,model),ax) in enumerate(zip(raw,axes.flat)):
        draw_curve(ax,ds,model,field,i==0)
        if i<2:ax.set_xlabel('')
        if i%2:ax.set_ylabel('')
        single,one=plt.subplots(figsize=(7.5,5.25),layout='constrained')
        draw_curve(one,ds,model,field,True)
        stem=panels/f'figure_{number:02}_{ds}_{model}'
        single.savefig(stem.with_suffix('.pdf'))
        single.savefig(stem.with_suffix('.png'),dpi=320)
        plt.close(single)
    save(fig,number)

# 3: measured isolated process / 4 queries, with matching accuracy.
r=read('runtime')
fig,axes=plt.subplots(2,2,figsize=(12.5,9));fig.subplots_adjust(left=.09,right=.97,top=.89,bottom=.205,hspace=.43,wspace=.23)
head(fig,'Runtime and retention error (4 links, d = 72, k = 4)')
hi=['P6','gradient_search','ig_search','owen_search','forward','backward','P2','P4']
runtime_marks=dict(zip(hi,['o','s','^','D','P','X','v','h']))
for i,((ds,model),ax) in enumerate(zip(raw,axes.flat)):
    a=r.query('dataset==@ds and model==@model')
    front=a[a.frontier].sort_values('amortized_four_s')
    ax.step(front.amortized_four_s,front.panel,where='post',color='#485d68',ls='--',lw=1.2,zorder=1)
    for t in a.itertuples():
        marked=t.method in hi
        ax.scatter(t.amortized_four_s,t.panel,s=70 if marked else 29,marker=runtime_marks.get(t.method,'o'),facecolor=colors[t.method] if marked else 'white',edgecolor='white' if marked else '#586b74',linewidth=.8,zorder=4 if marked else 2)
        if t.frontier:ax.scatter(t.amortized_four_s,t.panel,s=125,facecolor='none',edgecolor='#263b44',lw=1,zorder=5)
    ax.set_title(name(ds,model),loc='center');ax.set_xscale('log');ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlim(1.5,40);ax.set_xticks([2,5,10,20,40],[2,5,10,20,40])
    ax.set_yscale('log');ax.set_ylim(a.panel.min()*.86,a.panel.max()*1.18)
    ticks=[v for v in [.004,.006,.008,.01,.015,.02,.03,.05,.08,.12,.2] if ax.get_ylim()[0]<v<ax.get_ylim()[1]]
    ax.set_yticks(ticks,[f'{v:g}' for v in ticks]);ax.minorticks_off();grid(ax)
    if i%2==0:ax.set_ylabel('Retention error (log scale)')
    if i>=2:ax.set_xlabel('Elapsed seconds per link (log scale)')
h=[Line2D([],[],ls='',marker=runtime_marks[m],ms=8,color=colors[m],label=labels[m]) for m in hi]
h.extend([Line2D([],[],ls='',marker='o',mfc='white',mec='#586b74',label='Other measured methods'),Line2D([],[],ls='--',marker='o',mfc='none',color='#485d68',label='Observed frontier')])
legend(fig,h,5,.006)
save(fig,3)

# 4: individual ablations on a separate cohort.
pr=read('pruning')
order=['full','factual_origin','single_slope','magnitude','no_feedback','single_moves','less_depth']
names=['Full ReLoSwap','Factual-state gradient','One reference gradient','Magnitude initializer','No measured intercept','Single swaps only','One fewer search round']
fig,axes=plt.subplots(1,2,figsize=(10.5,5.3));fig.subplots_adjust(left=.235,right=.945,top=.86,bottom=.13,wspace=.24)
head(fig,'ReLoSwap ablation (4 links per dataset)')
for j,(ds,ax) in enumerate(zip(['wiki','reddit'],axes)):
    a=pr.query('dataset==@ds').groupby(['method','query']).panel.mean().groupby(level=0).mean().loc[order]
    ax.axvline(a['full'],ls='--',color=colors['P6'],lw=1)
    for i,(m,val) in enumerate(a.items()):
        ax.plot([a['full'],val],[i,i],color='#a8b8bd',lw=2)
        ax.scatter(val,i,color=colors['P6'] if m=='full' else '#556b83',s=45,zorder=3)
        ax.annotate(f'{val:.4f}',(val,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=.4))
    low,high=a.min(),a.max();ax.set_xlim(low-(high-low)*.19,high+(high-low)*.39)
    ax.set_ylim(6.55,-.55);ax.set_yticks(range(7),names if j==0 else ['']*7);ax.tick_params(axis='y',length=0)
    ax.set_title(name(ds,['TGN','TGAT'][j]),loc='center');ax.set_xlabel('Mean retention error (logits)');grid(ax,'x');ax.xaxis.set_major_locator(MaxNLocator(5))
save(fig,4)

# 6: true per-link distributions, preserving every recorded observation.
q=read('query_means')
methods=['P6','P2','P4','gradient_search','ig_search','owen_complete_search','ablation_search']
fig,axes=plt.subplots(3,2,figsize=(11.0,9.1));fig.subplots_adjust(left=.145,right=.975,top=.90,bottom=.09,hspace=.42,wspace=.15)
head(fig,'Retention error on unseen references')
for i,((ds,model),ax) in enumerate(zip(settings,axes.flat)):
    ms=methods+(['forward_complete'] if ds=='uci' else [])
    for y,m in enumerate(ms):
        a=q.query('dataset==@ds and model==@model and method==@m').sort_values('query').unseen.to_numpy()
        assert len(a)==24
        z=np.linspace(-.21,.21,len(a))[np.random.default_rng(125).permutation(len(a))]
        ax.scatter(a,y+z,s=10,color=colors[m],alpha=.55,edgecolors='none',zorder=2)
        l,med,u=np.quantile(a,[.25,.50,.75])
        ax.plot([l,u],[y,y],color=colors[m],lw=3.4,solid_capstyle='round',zorder=3)
        ax.scatter(med,y,marker='|',color='#172e3d',s=84,zorder=4)
    ax.set_yticks(range(len(ms)),[labels[m] for m in ms] if i%2==0 else ['']*len(ms),fontsize=9)
    ax.set_ylim(len(ms)-.45,-.55);ax.tick_params(axis='y',length=0);ax.set_xlim(left=0)
    ax.set_title(name(ds,model)+('  ·  derived channels' if ds=='uci' else ''),loc='center',fontsize=12)
    grid(ax,'x');ax.xaxis.set_major_locator(MaxNLocator(5))
    if i>=4:ax.set_xlabel('Mean unseen retention error (logits)')
save(fig,6)

# 7: query and chronological-block intervals; reproduced independently.
pairs=read('paired')
ms=['gradient_search','ig_search','owen_complete_search','P2']
fig,axes=plt.subplots(2,2,figsize=(12,8));fig.subplots_adjust(left=.16,right=.975,top=.89,bottom=.18,hspace=.47,wspace=.14)
head(fig,'In-panel retention error difference (ReLoSwap minus baseline)')
for i,((ds,model),ax) in enumerate(zip(raw,axes.flat)):
    a=pairs.query("dataset==@ds and model==@model and metric=='panel'").set_index('baseline').loc[ms]
    ax.axvline(0,ls='--',lw=1,color='#60717c')
    for j,(m,row) in enumerate(a.iterrows()):
        for y,lo,h,mark,c in [(j-.12,row.lo,row.hi,'o','#336785'),(j+.12,row.block_lo,row.block_hi,'s','#b96328')]:
            ax.plot([lo,h],[y,y],lw=2,color=c)
            ax.scatter([lo,h],[y,y],marker='|',color=c,s=36)
            ax.scatter(row.difference,y,marker=mark,color=c,s=25)
    ax.set_yticks(range(len(ms)),[labels[m] for m in ms] if i%2==0 else ['']*len(ms),fontsize=10)
    ax.set_ylim(3.5,-.55);ax.margins(x=.085);ax.tick_params(axis='y',length=0);ax.set_title(name(ds,model),loc='center');grid(ax,'x');ax.xaxis.set_major_locator(MaxNLocator(5))
    if i>=2:ax.set_xlabel('Paired mean difference (logits)')
legend(fig,[Line2D([],[],lw=2,color=c,marker=m,label=t) for c,m,t in [('#336785','o','95% query bootstrap'),('#b96328','s','95% chronological-block bootstrap')]],2,.015)
save(fig,7)

# 8: includes every registered comparator, including incomplete budget tiers.
cov=read('coverage')
order=subset[1:]+rank+['owen','owen_search','owen_high','owen_high_search','forward','forward_high','forward_complete','backward']
extra={'owen':'Owen · low cap','owen_search':'Owen + search · low cap','owen_high':'Owen · two-link audit','owen_high_search':'Owen + search · two links','forward':'Forward greedy · low cap','forward_high':'Forward greedy · two links','forward_complete':'Forward greedy · UCI extension','backward':'Backward greedy · low cap'}
status_labels=['Supported win','Inconclusive','Supported loss','Not comparable','Not completed']
palette=['#95cdbc','#e4e8eb','#efa987','#d3cce0','#fcf7e8']
symbols=['W','·','L','—','×']
hm=[]
fig,axes=plt.subplots(1,2,figsize=(12.5,11.7));fig.subplots_adjust(left=.23,right=.975,top=.89,bottom=.09,wspace=.10)
head(fig,'Paired outcomes for ReLoSwap')
for i,(ax,metric) in enumerate(zip(axes,['panel','unseen'])):
    codes=np.zeros((len(order),6),int);ann={}
    for j,m in enumerate(order):
        for k,(ds,model) in enumerate(settings):
            co=cov.query('dataset==@ds and model==@model and method==@m').iloc[0]
            p=pairs.query('dataset==@ds and model==@model and baseline==@m and metric==@metric')
            if len(p):
                status=p.status.iat[0]
                level={'Supported win':0,'Supported loss':2}.get(status,1)
            else:level=3 if co.coverage.startswith('Not scheduled') else 4
            codes[j,k]=level;ann[j,k]=symbols[level]+('*' if co.coverage=='Partial' else '')
            hm.append(dict(method=m,metric=metric,dataset=ds,model=model,classification=status_labels[level],coverage=co.coverage))
    ax.imshow(codes,aspect='auto',interpolation='nearest',cmap=ListedColormap(palette),vmin=-.5,vmax=4.5)
    for (j,k),t in ann.items():ax.text(k,j,t,ha='center',va='center',fontsize=9,weight='bold' if t.startswith(('W','L')) else 'normal')
    ax.set_yticks(range(len(order)),[extra.get(m,labels.get(m,m)) for m in order] if i==0 else ['']*len(order),fontsize=9)
    ax.set_xticks(range(6),['Wiki\nTGN','Wiki\nTGAT','Reddit\nTGN','Reddit\nTGAT','UCI\nTGN','UCI\nTGAT'],fontsize=9)
    ax.xaxis.tick_top();ax.tick_params(length=0,pad=4)
    ax.set_title(['In-panel retention','Unseen-reference retention'][i],pad=14)
    for pos in [1.5,3.5]:ax.axvline(pos,color='white',lw=2)
    for pos in [7.5,16.5,20.5]:ax.axhline(pos,color='white',lw=2)
    for spine in ax.spines.values():spine.set_visible(False)
legend(fig,[Patch(fc=c,ec='#c2c7c8',lw=.5,label=t) for c,t in zip(palette,status_labels)],5,.018)
pd.DataFrame(hm).to_csv(OUT/'data/heatmap.csv',index=False)
save(fig,8)

# Browsable proof sheets of the delivered PNGs.
for start in (1,5):
    canvas=Image.new('RGB',(1600,1320),'white')
    for offset in range(4):
        im=Image.open(OUT/f'figure_{start+offset:02}.png').convert('RGB')
        im.thumbnail((784,638),Image.Resampling.LANCZOS)
        x=(offset%2)*800+(800-im.width)//2;y=(offset//2)*660+(660-im.height)//2
        canvas.paste(im,(x,y))
    canvas.save(OUT/f'preview_{start:02}_{start+3:02}.jpg',quality=90)
