"""Target-paired uncertainty for the three explanation tasks."""
import numpy as np
import pandas as pd
from analysis import interval, OUT
d=pd.read_csv(OUT/'test_groups.csv').query('novel').copy()
x=pd.read_csv(OUT/'test_cross_components.csv').query('novel').copy()
s=pd.read_csv(OUT/'test_selection.csv')
res=[]
def summarize(df,labels,cols):
    for metric in cols:
        v=df.groupby(['query','seed'])[metric].mean().groupby('query').mean()
        mean,lo,hi=interval(v)
        res.append(dict(**labels,metric=metric,mean=mean,lower=lo,upper=hi,n_targets=v.count()))
for title,t in [('all',d),('pairs',d[d['size']==2]),('cross_event_requests',d[d.scope=='cross'])]:
    t=t.copy()
    t['absolute_interaction']=abs(t.interaction)
    for dose in (1e-6,1e-4,1e-3):
        t[f'effect_over_{dose}']=abs(t.exact)>dose
    summarize(t,dict(task='effects',stratum=title),['interaction','absolute_interaction','material_interaction','material_effect','effect_over_0.0001','effect_over_0.001'])
x['absolute_between']=abs(x.between)
summarize(x,dict(task='effects',stratum='cross_event_decomposition'),['between','absolute_between','material_between'])
for m,t in s.groupby('method'):
    summarize(t,dict(task='selection',stratum=m),['regret','fraction','abs_effect'])
for m,t in pd.read_csv(OUT/'test_interaction.csv').groupby('method'):
    summarize(t,dict(task='interaction_estimation',stratum=m),['interaction_mae','material_sign'])
pd.DataFrame(res).to_csv(OUT/'test_secondary_intervals.csv',index=False)
