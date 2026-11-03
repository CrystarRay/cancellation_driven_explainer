"""Regenerate all publication figures and TeX tables from the bundled snapshots.

This script performs reporting only. It never fits a model or changes selectors.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
FIG = HERE / 'figures'
TAB = HERE / 'tables'
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'pdf.fonttype': 42,
                     'savefig.facecolor': 'white'})
BLUE, GREEN, ORANGE, GRAY, PURPLE = '#2864A0', '#008779', '#CF7435', '#6B7280', '#8753A3'
ORDER = ['memexplainer_native', 'mean_direction', 'mean_random_average',
         'mean_residual', 'agop8', 'agop_full_span', 'target_gradient', 'recency']
LABEL = dict(zip(ORDER, ['Native MemExplainer', 'Mean direction', 'Mean + random (4 seeds)',
                         'Mean + AGOP residual', 'Block AGOP top8', 'Block AGOP full span',
                         'Target gradient (no projection)', 'Recency']))
SHORT = dict(zip(ORDER, ['Native MemExplainer', 'Mean', 'Mean + random',
                         'Mean + residual', 'AGOP top8', 'AGOP full span',
                         'Target gradient', 'Recency']))
COLORS = dict(zip(ORDER, [ORANGE, BLUE, '#91A3B5', GREEN, PURPLE, '#C191B6', '#293846', '#A7987C']))


def read(group, filename):
    return pd.read_csv(HERE / 'data' / group / filename)


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight', dpi=190)
    plt.close(fig)


def box(ax, x, y, w, h, title, body, color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.015',
                              facecolor=color+'12', edgecolor=color, lw=1.3))
    ax.text(x+w/2, y+h*.76, title, ha='center', va='center', weight='bold', color=color, fontsize=11)
    ax.text(x+w/2, y+h*.36, body, ha='center', va='center', fontsize=9.3, linespacing=1.4)


def arrow(ax, a, b, color=GRAY):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=15, color=color, lw=1.4))


def schematics():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    box(ax,.025,.61,.26,.29,'1. Memory sensitivity',
        'Fix model + history + node\nDifferent partner queries\nGradient wrt 172D memory')
    box(ax,.37,.61,.26,.29,'2. AGOP geometry',
        r'$A = \mathrm{mean}(gg^\top)$'+'\nEigendecomposition\nMean + orthogonal residuals')
    box(ax,.715,.61,.26,.29,'3. Held-out test',
        '64 fit / 64 held-out partners\nEqual-norm state perturbations\n20 new source nodes',GREEN)
    arrow(ax,(.29,.755),(.36,.755));arrow(ax,(.635,.755),(.705,.755))
    ax.text(.5,.50,'TRANSFER TEST: history state and query roles change',ha='center',
            color=ORANGE,weight='bold',fontsize=11)
    box(ax,.025,.08,.26,.29,'4. Event effects',
        'Candidate-only memory\nReplay each singleton deletion\nMemory delta + direct-read effect',PURPLE)
    box(ax,.37,.08,.26,.29,'5. Select exactly k',
        'Projected target gradient\nApproximate subset response\nExact search, k = 1,...,5',PURPLE)
    box(ax,.715,.08,.26,.29,'6. Native replay test',
        'Reset memory; replay selected S\nStrict / memory-only protocols\n60 queries; native MemExplainer',ORANGE)
    arrow(ax,(.29,.225),(.36,.225));arrow(ax,(.635,.225),(.705,.225))
    ax.text(.02,.98,'Two experiments, two distinct claims',fontsize=15,weight='bold',va='top')
    save(fig,'01_research_flow')

    fig, ax = plt.subplots(figsize=(11,5.4))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    ax.text(.02,.98,'What does deleting history actually do?',fontsize=15,weight='bold',va='top')
    ax.text(.02,.88,'Illustrative selection: S = {e2, e5, e9}. Original timestamps and batch boundaries are retained.',fontsize=10)
    for i in range(10):
        x=.05+i*.09; kept=i+1 in (2,5,9); c=GREEN if kept else GRAY
        ax.add_patch(FancyBboxPatch((x,.71),.060,.09,boxstyle='round,pad=.008',
                                    edgecolor=c,facecolor=c+'18',lw=1.2))
        ax.text(x+.03,.755,f'e{i+1}',ha='center',va='center',color=c)
        if not kept:ax.plot([x+.006,x+.054],[.724,.786],color=GRAY,lw=1)
    box(ax,.04,.37,.28,.24,'Reset and replay',
        'All node memories / messages reset\nOnly e2, e5, e9 update memory\nEarlier prefix memory is removed',GREEN)
    box(ax,.42,.42,.24,.19,'Strict',
        'Neighbor lookup restricted to S\nUse newly replayed memory',GREEN)
    box(ax,.42,.10,.24,.19,'Memory-only',
        'Original neighbor lookup H\nUse newly replayed memory',ORANGE)
    box(ax,.76,.26,.20,.24,'Compare to original',
        r'$|p_S-p_H|$'+'\nKL and logit difference\nLower = more faithful',BLUE)
    arrow(ax,(.18,.70),(.18,.63));arrow(ax,(.33,.51),(.405,.51))
    arrow(ax,(.33,.40),(.405,.20));arrow(ax,(.675,.51),(.75,.43));arrow(ax,(.675,.20),(.75,.32))
    ax.text(.04,.02,'Memory-only retains unselected temporal connections and their features; strict removes that access.',fontsize=10,color=GRAY)
    save(fig,'02_deletion_protocols')


def geometry_figures():
    cap=read('geometry','capture_table.csv')
    keys=['mean1','agop1','mean_random8','mean_residual8','agop8','diagonal8','residual7','random7']
    labels=['Mean (1D)','AGOP top1','Mean + random (8D)','Mean + residual (8D)',
            'AGOP top8','Diagonal AGOP (8 coords)','Residual only (7D)','Random complement (7D)']
    means=cap.groupby('method').heldout_capture.mean()
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.9),gridspec_kw={'width_ratios':[1.4,1]},layout='constrained')
    yy=np.arange(len(keys));values=np.array([means[k]*100 for k in keys])
    a.barh(yy,values,color=[BLUE,BLUE,GRAY,GREEN,GREEN,PURPLE,GREEN,GRAY],alpha=.9)
    a.set(yticks=yy,yticklabels=labels,xlim=(0,108),xlabel='Held-out gradient energy captured (%)')
    a.invert_yaxis();a.set_title('A. Sensitivity coverage: 20-node means',loc='left',fontsize=11)
    for y,v in zip(yy,values):a.text(v+1,y,f'{v:.2f}',va='center',fontsize=9)
    p=cap.pivot(index='anchor',columns='method',values='heldout_capture')
    for _,r in p.iterrows():b.plot([0,1],100*r[['mean_random8','mean_residual8']].to_numpy(),color=GRAY,alpha=.45,lw=1)
    b.scatter(np.zeros(len(p)),p.mean_random8*100,color=GRAY,s=22,zorder=3)
    b.scatter(np.ones(len(p)),p.mean_residual8*100,color=GREEN,s=22,zorder=3)
    b.set(xticks=[0,1],xticklabels=['Mean + random','Mean + residual'],xlim=(-.25,1.25),
          ylim=(35,102),ylabel='Held-out capture (%)')
    b.set_title('B. Equal 8D budget: 20 / 20 wins',loc='left',fontsize=11)
    b.grid(axis='y',alpha=.15)
    save(fig,'03_geometry_coverage')

    response=read('geometry','response_table.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(10.5,4.5),layout='constrained')
    for amp,marker in [(.001,'o'),(.01,'^')]:
        p=response[response.relative_amplitude==amp].pivot(index='anchor',columns='method',values='actual_energy')
        a.scatter(p.random7,p.residual7,s=35,marker=marker,label=f'{100*amp:g}% amplitude',alpha=.8)
    lo,hi=1e-5,2e-2
    a.plot([lo,hi],[lo,hi],'--',color=GRAY,lw=1,label='Equal response')
    a.set(xscale='log',yscale='log',xlim=(lo,hi),ylim=(lo,hi),
          xlabel='Random complement: actual energy',ylabel='Learned residual: actual energy')
    a.set_title('A. Real model response beyond the mean',loc='left',fontsize=11);a.legend(fontsize=9)
    summary=response.groupby(['relative_amplitude','method']).actual_energy.mean()
    x=np.arange(2);w=.32
    rv=[summary.loc[(v,'random7')] for v in [.001,.01]]
    lv=[summary.loc[(v,'residual7')] for v in [.001,.01]]
    b.bar(x-w/2,rv,w,color=GRAY,label='Random complement (7D)')
    b.bar(x+w/2,lv,w,color=GREEN,label='Learned residual (7D)')
    for xx,r,l in zip(x,rv,lv):b.text(xx,l*1.05,f'{l/r:.2f}x',ha='center',weight='bold')
    b.set(xticks=x,xticklabels=['0.1% amplitude','1% amplitude'],ylabel='Mean squared logit change / perturbation²',ylim=(0,.006))
    b.set_title('B. Ratio of mean energies, not accuracy',loc='left',fontsize=11);b.legend(loc='upper right',fontsize=8)
    save(fig,'04_actual_responses')


def event_figures():
    agg=read('events','aggregate_table.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,5.7),sharey=True)
    for ax,protocol,title in zip(axes,['strict','official_memory_only'],['Strict: memory + neighbors','Memory replay, original neighbors']):
        d=agg[agg.protocol==protocol]
        for i,k in enumerate(ORDER):
            r=d[d.method==k].sort_values('budget')
            ax.plot(r.budget,r.probability_difference,label=SHORT[k],color=COLORS[k],
                    marker=['s','o','v','D','^','P','X','>'][i],ms=5,lw=2 if k=='mean_residual' else 1.35,
                    linestyle='--' if k in ['mean_random_average','recency'] else '-')
        ax.axvline(3,color=GRAY,lw=.8,alpha=.3)
        ax.set(xticks=range(1,6),xlabel='Number of retained events k',ylim=(.10,.32))
        ax.set_title(title,fontsize=11,loc='left');ax.grid(alpha=.15)
    axes[0].set_ylabel('Mean absolute probability error (lower is better)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8.5,frameon=False,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(bottom=.23,wspace=.16,top=.9)
    save(fig,'05_fidelity_curves')

    paired=read('events','paired_comparisons.csv')
    controls=['memexplainer_native','mean_direction','mean_random_average','target_gradient','agop8','agop_full_span']
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=True,layout='constrained')
    for ax,protocol,title in zip(axes,['strict','official_memory_only'],['Strict, k = 3','Memory-only, k = 3']):
        p=paired[(paired.protocol==protocol)&(paired.budget==3)&(paired.metric=='probability_difference')].set_index('control').loc[controls]
        m=p.mean_difference.to_numpy();lo=p.descriptive_ci_low.to_numpy();hi=p.descriptive_ci_high.to_numpy()
        yy=np.arange(len(p));ax.errorbar(m,yy,xerr=np.vstack([m-lo,hi-m]),fmt='o',color=GREEN,ecolor=GRAY,capsize=4)
        ax.axvline(0,color=ORANGE,lw=1.2);ax.set(yticks=yy,yticklabels=[SHORT[k] for k in controls],
            xlim=(-.09,.08),xlabel='Error difference: mean + residual minus control')
        ax.set_title(title,loc='left',fontsize=11);ax.grid(axis='x',alpha=.15)
    axes[0].invert_yaxis()
    save(fig,'06_paired_differences')

    blocks=read('events','geometry_blocks.csv')
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'width_ratios':[1,1.25]},layout='constrained')
    counts=blocks.empirical_rank.value_counts().sort_index()
    a.bar(counts.index,counts.values,color=PURPLE)
    for rank,n in counts.items():a.text(rank,n+2,str(n),ha='center',fontsize=9)
    a.axvline(8,color=ORANGE,ls='--',label='Nominal 8D budget')
    a.set(xticks=range(1,10),xlabel='Numerical rank of local fitted AGOP',ylabel='Number of node/query blocks',ylim=(0,133))
    a.set_title('A. Candidate-history fits: 389 / 390 rank < 8',loc='left',fontsize=10.5);a.legend(fontsize=8)
    keys=['mean_direction','mean_random_average','mean_residual','agop8','agop_full_span','target_gradient']
    d=agg[(agg.protocol=='strict')&(agg.budget==3)].set_index('method')
    values=100*d.loc[keys,'target_gradient_capture'].to_numpy();yy=np.arange(len(keys))
    b.barh(yy,values,color=[COLORS[k] for k in keys]);b.set(yticks=yy,yticklabels=[SHORT[k] for k in keys],
            xlim=(0,113),xlabel='Current target gradient energy retained (%)')
    b.invert_yaxis();b.set_title('B. New bridge setting: equal-case means',loc='left',fontsize=10.5)
    for y,v in zip(yy,values):b.text(v+1,y,f'{v:.1f}',va='center',fontsize=9)
    save(fig,'07_transfer_diagnostics')


def tex_table(name, headers, rows, spec):
    text=['\\begin{tabular}{'+spec+'}', '\\toprule', ' & '.join(headers)+r' \\', '\\midrule']
    text += [' & '.join(map(str,row))+r' \\' for row in rows]
    text += ['\\bottomrule','\\end{tabular}']
    (TAB/f'{name}.tex').write_text('\n'.join(text)+'\n')


def tables():
    agg=read('events','aggregate_table.csv')
    for protocol in ['strict','official_memory_only']:
        p=agg[agg.protocol==protocol].pivot(index='method',columns='budget',values='probability_difference')
        tex_table('budget_'+protocol,['方法']+[f'$k={k}$' for k in range(1,6)],
                  [[SHORT[m]]+[f'{p.loc[m,k]:.5f}' for k in range(1,6)] for m in ORDER],'lrrrrr')
    p=agg[agg.budget==3].set_index(['protocol','method'])
    tex_table('keep3_metrics',['方法','Strict $D_p$','Strict KL','Memory-only $D_p$','Memory-only KL'],
        [[SHORT[m]]+[f'{p.loc[(q,m),metric]:.5f}' for q in ['strict','official_memory_only']
          for metric in ['probability_difference','kl']] for m in ORDER],'lrrrr')
    pa=read('events','paired_comparisons.csv')
    for protocol in ['strict','official_memory_only']:
        p=pa[(pa.protocol==protocol)&(pa.budget==3)&(pa.metric=='probability_difference')]
        tex_table('paired_'+protocol,['对照','$\\Delta$ 均值','胜/平/负','描述性 95\\% 区间'],
          [[SHORT[r.control],f'{r.mean_difference:+.5f}',f'{r.wins}/{r.ties}/{r.losses}',
           f'[{r.descriptive_ci_low:+.5f}, {r.descriptive_ci_high:+.5f}]'] for r in p.itertuples()], 'lrrr')
    bt=read('events','by_time_table.csv')
    p=bt[(bt.protocol=='strict')&(bt.budget==3)].pivot(index='method',columns='stop',values='probability_difference')
    tex_table('timepoints',['方法','142000','146000','150000'],
              [[SHORT[m]]+[f'{p.loc[m,s]:.5f}' for s in [142000,146000,150000]] for m in ORDER],'lrrr')
    cap=read('geometry','capture_table.csv')
    p=cap.groupby('method').heldout_capture.mean()
    keys=['mean1','agop1','mean_random8','mean_residual8','agop8','diagonal8','residual7','random7']
    labels=['Mean','AGOP top1','Mean + random','Mean + residual','AGOP top8','Diagonal AGOP','Residual only','Random complement']
    tex_table('geometry_capture',['空间','维数','留出梯度能量覆盖'],
              [[label,str(rank),f'{p[k]*100:.2f}\\%'] for k,label,rank in zip(keys,labels,[1,1,8,8,8,8,7,7])],'lrr')
    r=read('geometry','response_table.csv').groupby(['relative_amplitude','method']).mean(numeric_only=True)
    tex_table('geometry_responses',['幅度','空间','实际响应能量','实际/留出梯度预测','RMS logit 变化'],
      [[f'{amp*100:g}\\%',label,f'{r.loc[(amp,k),"actual_energy"]:.6f}',
        f'{r.loc[(amp,k),"actual_over_test"]:.6f}',f'{r.loc[(amp,k),"rms_logit_change"]:.6f}']
       for amp in [.001,.01] for k,label in [('residual7','Residual (7D)'),('random7','Random (7D)'),
        ('mean_residual8','Mean + residual'),('mean_random8','Mean + random')]],'llrrr')
    s=read('events','surrogate_error.csv')
    s=s[(s.protocol=='strict')&(s.budget==3)].set_index('method')
    tex_table('surrogate',['方法','平均近似 logit 误差','中位数','最大值'],
        [[SHORT[m]]+[f'{s.loc[m,c]:.5f}' for c in ['mean','median','max']] for m in ORDER if m!='recency'],'lrrr')


if __name__=='__main__':
    provenance=json.loads((HERE/'SOURCE_DATA.json').read_text())
    for item in provenance['files']:
        assert hashlib.sha256((HERE/item['snapshot']).read_bytes()).hexdigest()==item['sha256'], item['snapshot']
    schematics();geometry_figures();event_figures();tables()
    print(f"Verified {len(provenance['files'])} source snapshots; generated 7 PDF/PNG figure pairs and 9 TeX tables.")
