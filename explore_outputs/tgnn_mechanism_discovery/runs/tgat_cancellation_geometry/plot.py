from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parents[2]
a=json.loads((BASE/'results/tgat_cancellation_geometry_analysis.json').read_text())
arms=['actual','same_history_direction','same_readout_direction','both_same']
labels=['Original\ndirections','Same history\ndirection','Same readout\ndirection','Both same\n(sanity check)']
fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,sharey=True)
for col,d in enumerate(('wikipedia','reddit')):
    for row,metric in enumerate(('oriented_retention','sign_opposition_retention')):
        ax=axes[row,col]
        ax.axvspan(2.7,3.3,color='gray',alpha=.07)
        for donor,offset,color,label in [('focal',-.08,'#207f9d','Primary focal direction'),('alternate',.08,'#bb7a23','Prespecified alternate direction')]:
            records=[a['datasets'][d]['replication']['old'][donor]['arms'][arm][metric] for arm in arms]
            means=np.array([r['mean'] for r in records])*100
            ci=np.array([r['bootstrap_95_interval'] for r in records])*100
            ax.errorbar(np.arange(4)+offset,means,yerr=np.maximum(0,np.vstack([means-ci[:,0],ci[:,1]-means])),fmt='o',capsize=4,color=color,markersize=7,label=label)
        ax.set_ylim(-3,104);ax.set_xticks(range(4),labels)
        ax.grid(axis='y',alpha=.2)
        ax.set_title(d.capitalize()+' — existing replication cohort')
        ax.set_ylabel('Qualified cancellation retained\n(same orientation, %)' if row==0 else 'Opposing signs retained\n(no magnitude threshold, %)',fontsize=10)
        if row==0 and col==0:ax.legend(loc='lower left',fontsize=9)
fig.suptitle('History-change directions versus path-readout directions\nFixed top attention + fixed downstream normalization/activation gates; individual vector norms preserved',fontsize=13)
fig.text(.5,.015,'Each query averages its original affine positives; 95% query-bootstrap intervals. Alternate-direction denominators exclude undefined donors.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.04,1,.91])
for suffix in ('png','pdf'):fig.savefig(BASE/f'TGAT_CANCELLATION_GEOMETRY.{suffix}',dpi=180,bbox_inches='tight')
