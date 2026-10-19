from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parents[2]
a=json.loads((BASE/'results/tgat_cancellation_channels_analysis.json').read_text())
arms=['full','fixed_attention','attention_only','value_only','root_only']
labels=['Normal\nTGAT','Attention\nfixed','Attention\nonly','Value\nonly','Root bypass\nonly']
fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
for col,dataset in enumerate(('wikipedia','reddit')):
    for row,key in enumerate(('rate','retention')):
        ax=axes[row,col]
        for split,offset,color,face in [('development',-.1,'#808080','white'),('replication',.1,'#207f9d','#207f9d')]:
            stats=[a['datasets'][dataset][split]['old']['arms'][arm][key] for arm in arms]
            means=np.array([s['mean'] for s in stats])*100
            ci=np.array([s['bootstrap_95_interval'] for s in stats])*100
            ax.errorbar(np.arange(len(arms))+offset,means,yerr=np.maximum(0,np.vstack([means-ci[:,0],ci[:,1]-means])),
                fmt='o',capsize=4,color=color,markerfacecolor=face,markersize=7,label=split.capitalize())
        ax.set_xticks(np.arange(len(arms)),labels)
        ax.set_ylim(-3,103 if key=='retention' else max(40,1.15*max(means)))
        ax.grid(axis='y',alpha=.2)
        ax.set_ylabel('Query-weighted cancellation rate (%)' if key=='rate' else 'Retention among normal-TGAT cancellations (%)')
        if row==0:ax.set_title(dataset.capitalize()+': 100 development + 100 new queries')
        if col==0 and row==0:ax.legend()
fig.suptitle('Which TOP aggregation channels support historical-path cancellation?\nOriginal frozen TGAT; 95% query-bootstrap intervals',fontsize=14)
fig.tight_layout(rect=[0,0,1,.92])
for suffix in ('png','pdf'):
    fig.savefig(BASE/f'TGAT_CANCELLATION_CHANNELS.{suffix}',dpi=180,bbox_inches='tight')
