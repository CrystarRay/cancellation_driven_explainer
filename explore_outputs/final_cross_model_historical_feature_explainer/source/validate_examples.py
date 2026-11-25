"""Compare published example masks to a separate native keep/remove path, on every donor."""
from hosts import *
from pathlib import Path
def replay(ds,m,sd):
    h=Host(ds,m,sd);sample=read(ROOT/f'tables/example_{ds}_{m}_{sd}.json');r=next(r for r in read(ROOT/f'configs/{ds}_cohort.json') if r['query']==sample['query'])
    g=game(h,r,sample['width']);dim=h.raw.shape[1]
    held=np.tile(g.x,(8,1));held[:,g.cols]=h.raw[np.ix_(r['withheld'],g.cols%dim)]
    g.refs=np.vstack([g.refs,held]);g.dx=g.x-g.refs;refs=[0,1,2,*range(25,33)]
    cols=[g.events.index(v['event_id'])*dim+v['feature_index'] if isinstance(g.events,list) else list(g.events).index(v['event_id'])*dim+v['feature_index'] for v in sample['selected_features']]
    s=[list(g.cols).index(c) for c in cols];diff={}
    for key in ['keep','remove']:
        points=g.points([s],refs,key=='keep');diff[key]=[]
        if ds=='wiki' and m=='TGN':
            for x in points:diff[key].append(rel.c.nativecheck(g,x))
        else:
            for x,y in zip(points,sample[key]):diff[key].append(abs(g.fn.original(torch.tensor(x))-y))
        assert max(diff[key])<(2e-8 if m=='TGN' and ds!='reddit' else 2e-5)
    dump(ROOT/f'tables/independent_{ds}_{m}_{sd}.json',dict(query=g.fn.query,errors=diff))
if __name__=='__main__':replay(sys.argv[1],sys.argv[2],int(sys.argv[3]))
