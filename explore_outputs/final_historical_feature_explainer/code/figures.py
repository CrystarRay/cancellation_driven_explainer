"""Vector figures for the paper and slides. All empirical panels read verified measurements."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1];T=ROOT/'tables';F=ROOT/'figures'
NAVY='#17334a';TEAL='#007e78';GOLD='#be691e';GRAY='#788995';PALE='#d8e5e5'
DS=['wiki','reddit'];TITLE=['Wikipedia TGN','Reddit TGAT']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9daeb7','axes.labelcolor':NAVY,'text.color':NAVY,'axes.titlecolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY,'axes.axisbelow':True,'pdf.fonttype':42})
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.09)
    fig.savefig(F/(name+'.png'),dpi=185,bbox_inches='tight',pad_inches=.09);plt.close(fig)
def facets(size=(9.4,3.15)):
    f,ax=plt.subplots(1,2,figsize=size,layout='constrained')
    for a,n in zip(ax,TITLE):a.set_title(n,loc='left',fontweight='bold')
    return f,ax
def conceptual():
    f,a=plt.subplots(figsize=(10,2.4));a.set_xlim(0,10);a.set_ylim(0,2.5);a.axis('off')
    for i,(head,body) in enumerate([('Reference panel','Replace eligible values\nwith three fitting vectors.'),('Signed start','Take three gradients.\nBalance a size-k subset.'),('Measured swaps','Replay the initializer.\nTest up to four edits.'),('Verification','Fix the mask. Test keep\nand remove on 11 refs.')]):
        x=.08+2.49*i
        a.add_patch(FancyBboxPatch((x,.40),2.19,1.44,boxstyle='round,pad=0.06',facecolor='#edf6f4' if i!=3 else '#fcf1e5',edgecolor=TEAL if i!=3 else GOLD,linewidth=1.3))
        a.text(x+.1,1.46,head,fontsize=11,weight='bold');a.text(x+.1,.94,body,va='center',fontsize=9)
        if i<3:a.annotate('',(x+2.42,1.1),(x+2.23,1.1),arrowprops={'arrowstyle':'->','color':NAVY})
    a.text(.04,2.1,'CONCEPTUAL  /  From chronological inputs to a verified explanation',fontsize=11,weight='bold');save(f,'01_pipeline')
    f,a=plt.subplots(figsize=(6.8,2.8),layout='constrained');x=np.linspace(0,1,90)
    a.plot(x,.2+.85*x-.69*x*x+.37*x**3,color=NAVY,lw=2.7,label='Illustrative logit along one restoration direction')
    a.plot(x[:53],.2+.85*x[:53],'--',color=TEAL,lw=2.1,label='Local tangent at the replacement value')
    a.scatter([0],[.2],s=45,color=TEAL,clip_on=False);a.set_xticks([0,1],['Reference value','Factual value']);a.set_yticks([]);a.set_ylabel('Model logit');a.legend(loc='lower right',fontsize=8,frameon=False);a.set_title('CONCEPTUAL  /  A local slope estimates the start of restoration',loc='left',fontsize=11,fontweight='bold');save(f,'02_reference_gradient')
def measured(example):
    totals=pd.read_csv(T/'retrospective.csv');v=totals.set_index(['dataset','method']);width=pd.read_csv(T/'by_width.csv')
    methods=['P6','P2','P4','wrap_author8','wrap_ig','forward','author8','ig'];names=['P6','P2','P4','Owen + search','IG + search','Forward greedy','Owen ranking','IG ranking']
    f,aa=facets((9.1,3.35))
    for a,ds in zip(aa,DS):
        r=v.loc[ds].loc[methods];a.barh(names,r.panel,color=[TEAL]+[GRAY]*4+[GOLD,PALE,PALE]);a.invert_yaxis();a.set_xlabel('Mean in-panel retention error');a.grid(axis='x',alpha=.17)
    save(f,'03_main')
    pairs=pd.read_csv(T/'paired_checks.csv');f,aa=facets((9.1,2.0))
    for a,ds in zip(aa,DS):
        z=pairs[(pairs.dataset==ds)&(pairs.metric=='panel')&(pairs.method=='wrap_author8')].iloc[0]
        a.axvline(0,color=GRAY,lw=1,ls='--');a.errorbar(z.difference,0,xerr=[[z.difference-z.lo975],[z.hi975-z.difference]],fmt='o',color=TEAL,lw=2.5,capsize=5);a.set_xlim(z.lo975*1.23,abs(z.lo975)*.13);a.set_ylim(-.6,.65);a.set_yticks([]);a.set_xlabel('P6 minus Owen + search (logits)');a.text(z.difference,.28,f'{z.difference:+.5f}',ha='center',weight='bold');a.tick_params(axis='x',labelsize=8);a.locator_params(axis='x',nbins=4)
    save(f,'05_owen_paired')
    frontier_methods=['P6','P2','P4','ordinary','mask','forward','perm_guided','signed_balance','IG3_exchange']
    f,aa=facets((9.1,3.1))
    for a,ds in zip(aa,DS):
        t=v.loc[ds];t=t[(t.settings==(384 if ds=='wiki' else 128)) & (t.index.str.startswith('wrap_')|t.index.isin(frontier_methods))].copy()
        a.scatter(t.total_s,t.panel,color=GRAY,alpha=.75,s=24);o=t.sort_values('total_s');o=o[o.panel<o.panel.cummin().shift(1,fill_value=np.inf)];a.step(o.total_s,o.panel,where='post',color=TEAL,lw=1)
        for m,label,col,mrk in [('P6','P6',TEAL,'D'),('wrap_author8','Owen + search',NAVY,'s'),('forward','Forward greedy',GOLD,'^')]:
            a.scatter(t.loc[m,'total_s'],t.loc[m,'panel'],color=col,marker=mrk,s=47,label=label,zorder=3)
        a.set_xscale('log');a.set_xlabel('Standalone seconds (log scale)');a.set_ylabel('In-panel retention error');a.grid(alpha=.18);a.legend(fontsize=8,frameon=False)
    save(f,'04_compute')
    f,aa=facets()
    for a,ds in zip(aa,DS):
        for m,col,marker in [('P6',TEAL,'D'),('wrap_author8',NAVY,'s'),('forward',GOLD,'^'),('P2',GRAY,'o')]:
            t=width[(width.dataset==ds)&(width.method==m)].sort_values('d');a.plot(t.d,t.panel,marker=marker,color=col,label=dict(zip(methods,names))[m]);a.set_xticks([576,1152]);a.set_xlim(460,1270)
        a.set_xlabel('Eligible coordinates');a.set_ylabel('In-panel retention error');a.legend(frameon=False,fontsize=8);a.grid(axis='y',alpha=.18)
    save(f,'06_width')
    f,aa=facets()
    for a,ds in zip(aa,DS):
        for i,m in enumerate(['P6','P2','P4','wrap_author8','forward']):
            t=v.loc[ds,m];a.plot([t.panel,t.unseen],[i,i],color=GRAY);a.scatter(t.panel,i,color=TEAL,label='Fitting panel' if i==0 else None,zorder=3);a.scatter(t.unseen,i,marker='D',color=GOLD,label='Withheld donors' if i==0 else None,zorder=3)
        a.set_yticks(range(5),['P6','P2','P4','Owen + search','Forward greedy']);a.invert_yaxis();a.set_xlabel('Mean retention error');a.legend(frameon=False,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=2);a.grid(axis='x',alpha=.18)
    save(f,'07_transfer')
    pr=pd.read_csv(T/'pruning.csv').set_index(['dataset','method']);f,aa=facets((9.2,2.9))
    for a,ds in zip(aa,DS):
        ms=['magnitude','no_feedback','single_moves','less_depth','single_slope','factual_origin'];delta=pr.loc[ds].loc[ms].panel-pr.loc[ds,'full'].panel
        a.barh(['Magnitude start','Static residual','Single swaps','One round','One baseline slope','Factual origin'],delta,color=np.where(delta>=0,GOLD,TEAL));a.axvline(0,color=NAVY,lw=.8);a.invert_yaxis();a.set_xlabel('Error change after component removal');a.grid(axis='x',alpha=.18)
    save(f,'08_ablation')
    ex=json.loads(example.read_text());k=ex['selected_features'];f,a=plt.subplots(figsize=(7.5,3),layout='constrained')
    a.barh([f"{r['event_id']}  /  {r['feature_index']}" for r in k],[r['signed_attribution'] for r in k],color=[TEAL if r['signed_attribution']>0 else GOLD for r in k]);a.invert_yaxis();a.axvline(0,color=NAVY,lw=.8);a.set_xlabel('Signed fitting-mean local credit (logits)');a.set_ylabel('Historical event  /  feature');a.grid(axis='x',alpha=.18);save(f,'09_example')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--example',type=Path,default=ROOT/'reproducibility/examples/complete_native_explanation.json');args=parser.parse_args();conceptual();measured(args.example)
