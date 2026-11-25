"""Describe pair nonadditivity on recorded development games. No method selection."""
from core4 import *
def main():
    rows=[]
    for rec in read('COHORT_MANIFEST.json'):
        ds,q=rec['dataset'],rec['query'];seed=11 if ds=='wiki' else 0
        file=OUT/f'runs/dev/{ds}_{q}_{seed}_8/oracle.npz'
        if not file.exists():continue
        g=game(rec,seed,8);o=np.load(file)
        start=time.perf_counter();before=g.counts().copy();single=g.y-g.evaluate([[i] for i in range(8)],[0,1,2],False)
        elapsed=time.perf_counter()-start;count=g.counts()-before
        for a,b in combinations(range(8),2):
            j=np.flatnonzero(o['masks']==(1<<a)+(1<<b))[0]
            joint=g.y-o['remove'][j,:3]
            for ri in range(3):
                rows.append(dict(dataset=ds,query=q,seed=seed,reference=int(g.ids[ri]),event_a=int(g.events[g.cols[a]//172]),coord_a=g.cols[a]%172,event_b=int(g.events[g.cols[b]//172]),coord_b=g.cols[b]%172,
                           same_event=g.cols[a]//172==g.cols[b]//172,single_a=single[a,ri],single_b=single[b,ri],joint=joint[ri],excess=joint[ri]-single[a,ri]-single[b,ri],new_worlds_per_game=int(count[0]),seconds_per_game=elapsed))
    table('pair_interactions.csv',rows)
if __name__=='__main__':main()
