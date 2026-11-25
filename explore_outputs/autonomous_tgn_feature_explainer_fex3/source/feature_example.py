"""Draw a preassigned example with individual signed feature interventions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from explain_query import ROOT, explain

def main(method):
    q=int(pd.read_csv(ROOT/'cohort.csv').query('split=="test"').sort_values('batch').iloc[0]['query'])
    if not (ROOT/'candidate_lock.json').exists():raise RuntimeError('Candidate decision lock required')
    f,s=explain(q,11,2,method,8)
    f.to_csv(ROOT/'example_features.csv',index=False)
    (ROOT/'example_feature_effects.json').write_text(json.dumps(s,indent=2)+'\n')
    fig,ax=plt.subplots(figsize=(8.4,5.4),layout='constrained')
    y=np.arange(len(f))
    ax.barh(y,f.signed_single_replacement_logit,color='#90bcb8',height=.56,label='Measured single-coordinate replacement')
    ax.scatter(f.signed_method_score,y,marker='D',s=28,color='#61365c',label='Signed attribution')
    ax.axvline(0,color='#34403b',linewidth=.8)
    ax.set_yticks(y,[f'e{e}  ·  column {j}' for e,j in zip(f.event_id,f.feature_coordinate)])
    ax.invert_yaxis();ax.grid(axis='x',alpha=.18);ax.spines[['top','right','left']].set_visible(False)
    ax.set_xlabel('Signed logit units (observed relative to fitting reference)')
    ax.set_title(f'Query {q}   ·   {int(f.target_source.iloc[0])} → {int(f.target_destination.iloc[0])}   ·   seed 11\n{method}   |   eight selected historical feature coordinates',loc='left',fontsize=13)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),frameon=False,fontsize=9)
    fig.savefig(ROOT/'figures/first_target_historical_features.png',dpi=185)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',default='ig16')
    main(p.parse_args().method)
