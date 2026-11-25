"""Functional influence from previously evaluated exact singleton replacements."""
from data import *
rows=[]
for f in sorted((ROOT/'runs/singleton').glob('*/credits.npz')):
    ds,m,s,q,d=f.parent.name.split('_')
    with np.load(f) as scores:v=np.abs(scores['ablation.4'])
    rows.append(dict(dataset=ds,model=m,seed=int(s),query=int(q),d=int(d),mean_abs=v.mean(),max_abs=v.max(),fraction_above_0p00001=(v>1e-5).mean(),fraction_above_0p001=(v>1e-3).mean()))
table=pd.DataFrame(rows);table.to_csv(ROOT/'tables/singleton_signal.csv',index=False)
table.groupby(['dataset','model','d'])[['mean_abs','max_abs','fraction_above_0p00001','fraction_above_0p001']].mean().to_csv(ROOT/'tables/signal_by_width.csv')
