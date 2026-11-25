"""Shared candidate-world budget across queries using only initial native residuals."""
from base import *
def run(ds):
    cases=[];result=[]
    for rec in queries():
        if rec['split']!='dev' or rec['dataset']!=ds:continue
        s=11 if ds=='wiki' else 0;p=ROOT/f"runs/dev/{ds}_{rec['query']}_{s}"
        cases.append((rec,load(p/'trajectory.json'),game(rec,s,True)))
    for k in BUDGETS:
        order=sorted(range(len(cases)),key=lambda j:min(max(abs(cases[j][2].y-np.array(a['retained']))) for a in cases[j][1][f'C_three.{k}']['trace'] if a['stage']==0))
        for j,(r,tr,g) in enumerate(cases):
            limit=[1,1,2,3,3][order.index(j)]
            for label,n in [('shared_adaptive',limit),('fixed',2)]:
                logs=[a for a in tr[f'C_three.{k}']['trace'] if a['stage']<=n]
                v=min(logs,key=lambda a:max(abs(g.y-np.array(a['retained']))))
                y=g.evaluate([v['mask']],list(range(25,33)))[0]
                result.append(dict(dataset=ds,query=r['query'],k=k,mode=label,rounds=n,worlds=4+len(logs)*3,worst=max(abs(g.y-np.array(v['retained']))),out_mean=abs(g.y-y).mean()))
    df=pd.DataFrame(result);assert df.groupby('mode').worlds.sum().nunique()==1
    df.to_csv(ROOT/f'tables/allocation_{ds}.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
