from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parents[2]
a=json.loads((BASE/'results/tgat_cancellation_nonlinearity_analysis.json').read_text())
arms=['native','freeze_ln','freeze_merger_relu','freeze_decoder_relu','freeze_ln_merger','freeze_ln_decoder','freeze_both_relus','freeze_all']
labels=['Native','LN','Merger\nReLU','Decoder\nReLU','LN +\nMerger','LN +\nDecoder','Both\nReLUs','All three']
fig,axes=plt.subplots(2,2,figsize=(15,8),sharex=True,sharey=True)
for row,mode in enumerate(('dynamic_attention','fixed_attention')):
    for col,dataset in enumerate(('wikipedia','reddit')):
        ax=axes[row,col]
        ax.axvspan(6.65,7.35,color='#207f9d',alpha=.08)
        for split,offset,color,face,label in [('development',-.1,'#808080','white','Existing development cohort'),('replication',.1,'#207f9d','#207f9d','Existing replication cohort')]:
            records=[a['datasets'][dataset][split]['old'][mode]['arms'][arm]['oriented_retention'] for arm in arms]
            means=np.array([r['mean'] for r in records])*100
            ci=np.array([r['bootstrap_95_interval'] for r in records])*100
            ax.errorbar(np.arange(8)+offset,means,yerr=np.maximum(0,np.vstack([means-ci[:,0],ci[:,1]-means])),fmt='o',capsize=3,color=color,markerfacecolor=face,markersize=6,label=label)
        ax.axhline(50,ls='--',color='black',alpha=.25)
        ax.set_ylim(-3,104)
        ax.set_xticks(np.arange(8),labels)
        ax.grid(axis='y',alpha=.15)
        ax.set_title(f'{dataset.capitalize()} — '+('normal top attention' if row==0 else 'fixed top attention'))
        ax.set_ylabel('Oriented cancellation retention (%)')
        if row==0 and col==0:ax.legend(fontsize=9,loc='lower left')
fig.suptitle('Does historical-path cancellation require changing LayerNorm statistics or ReLU gates?\nRetains qualification AND effect signs; reference = native downstream in the same attention condition',fontsize=14)
fig.text(.5,.015,'Operations on the x-axis are frozen at the direct-deletion reference; 95% query-bootstrap intervals. Cohorts reused from the previous study.',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.045,1,.91])
for suffix in ('png','pdf'):fig.savefig(BASE/f'TGAT_CANCELLATION_NONLINEARITY.{suffix}',dpi=180,bbox_inches='tight')
