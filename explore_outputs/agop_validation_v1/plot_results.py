"""Standalone research figure, generated directly from the audited summary."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
rows={r['setting']:r for r in json.loads((HERE/'SUMMARY.json').read_text())['settings']}
labels={'gradient':'Gradient (1)','mean_gradient':'|Mean gradient| (16)',
        'mean_abs_gradient':'Mean |gradient| (16)','agop_diagonal':'AGOP diagonal (16)',
        'agop_rank2':'AGOP rank-2 (16)','integrated_gradients':'IG (64)',
        'attention_sum':'Attention','recent':'Recent','random':'Random (32 average)'}
methods=list(labels)
colors={'agop_diagonal':'#d55e00','mean_abs_gradient':'#0072b2','gradient':'#009e73',
        'recent':'#8c564b','integrated_gradients':'#cc79a7','random':'#888888'}
fig,axs=plt.subplots(2,2,figsize=(13,9),gridspec_kw={'height_ratios':[1.25,1]},layout='constrained')
for col,(setting,title) in enumerate((('wikipedia_tgat','Wikipedia / TGAT'),('reddit_tgat','Reddit / TGAT'))):
    row=rows[setting]; ax=axs[0,col]
    vals=[row['methods'][m]['mean_spearman'] for m in methods]
    bars=ax.barh(np.arange(len(methods)),vals,color=[colors.get(m,'#b8c4ce') for m in methods])
    ax.set_yticks(np.arange(len(methods)),[labels[m] for m in methods]); ax.invert_yaxis()
    ax.set_xlim(-.035,.96); ax.set_xlabel('Mean within-query Spearman (n = 20)')
    ax.set_title(title + (' *' if col==0 else '')); ax.axvline(0,color='black',linewidth=.6)
    for b,v in zip(bars,vals): ax.text(max(v,0)+.012,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center',fontsize=9)
    ax=axs[1,col]
    for m in ('agop_diagonal','mean_abs_gradient','gradient','integrated_gradients','recent','random'):
        y=[row['methods'][m]['curves'][str(f)] for f in (.1,.25,.5)]
        ax.plot([10,25,50],y,marker='o',label=labels[m],color=colors[m],linewidth=1.8)
    ax.set_xticks([10,25,50]); ax.set_xlabel('Highest-ranked candidate events deleted (%)')
    ax.set_ylabel('Mean absolute logit change'); ax.set_ylim(bottom=0); ax.grid(alpha=.2)
axs[1,1].legend(fontsize=8,loc='lower right')
fig.suptitle('AGOP event attribution: ranking signal and joint-deletion behavior',fontsize=15)
fig.supxlabel('* Wikipedia: disclosed finite-difference resolution extension. Native TGN failed qualification.\nGradient methods: backward passes per estimate; contextual results average three fixed seeds.',fontsize=9)
fig.savefig(HERE/'results.png',dpi=180)
fig.savefig(HERE/'results.pdf')
plt.close(fig)
