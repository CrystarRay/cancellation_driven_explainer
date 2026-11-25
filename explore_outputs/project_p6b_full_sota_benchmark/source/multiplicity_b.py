"""Exploratory robustness checks supplementing the registered link bootstrap."""
from analyze_b import *
def main():
    z=pd.read_csv(T/'settings.csv');z=z[z.phase=='main'];rr=[];pp=[]
    for ds in ['wiki','reddit']:
        v=z[z.dataset==ds];p=v[v.method=='P6'];size=len(p);rows=[]
        for m in ROSTER:
            j=p.merge(v[v.method==m],on=KEY,suffixes=('_p','_b'))
            if len(j)!=size:continue
            x=(j.panel_p-j.panel_b).groupby(j['query']).mean().to_numpy()
            signs=1.-2.*((np.arange(1<<len(x))[:,None]>>np.arange(len(x)))&1)
            perm=abs(signs@x/len(x));raw=(perm>=abs(x.mean())-1e-12).mean()
            rows.append(dict(dataset=ds,method=m,difference=x.mean(),p_sign_flip=raw))
        order=sorted(rows,key=lambda a:a['p_sign_flip']);previous=0.
        for i,row in enumerate(order):
            previous=min(1.,max(previous,(len(ROSTER)-i)*row['p_sign_flip']));row['p_holm']=previous;rr.append(row)
        # Direct held-out paired differences. Four new link clusters support descriptive replication.
        fresh=pd.read_csv(T/'settings.csv');f=fresh[(fresh.phase=='fresh')&(fresh.dataset==ds)]
        a=f[f.method=='P6']
        for m,b in f.groupby('method'):
            if m=='P6':continue
            j=a.merge(b,on=KEY,suffixes=('_p','_b'))
            for key in ['panel','unseen','suppression']:
                x=(j[key+'_p']-j[key+'_b']).groupby(j['query']).mean()
                pp.append(dict(dataset=ds,method=m,metric=key,links=len(x),diff=x.mean(),min=x.min(),max=x.max(),wins=int((x>0).sum() if key=='suppression' else (x<0).sum())))
    save('secondary_holm',rr);save('prospective_paired',pp)
if __name__=='__main__':main()
