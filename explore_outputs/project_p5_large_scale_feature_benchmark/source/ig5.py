from enroll5 import *
def one(job):
    r,d=job;ds=r['dataset'];q=r['query'];sd=11 if ds=='wiki' else 0;g=load_game(r,sd,pools()[ds,q][str(d)])
    native=np.load(OUT/f'runs/dev/{ds}_{q}_{sd}_{d}/credits.npz');ig=native['ig.8'];base=g.value(g.refs[:1])[0]
    x,w=np.polynomial.legendre.leggauss(32);grad=g.grad(g.refs[0]+(x[:,None]+1)/2*g.dx[0]);ig32=(w@grad/2*g.dx[0])[g.cols]
    return dict(dataset=ds,query=q,d=d,complete16=abs(ig.sum()-(g.y-base)),complete32=abs(ig32.sum()-(g.y-base)),attribution_l1_difference=abs(ig-ig32).sum(),denom=abs(ig32).sum())
if __name__=='__main__':
    init();jobs=[(r,d) for r in read('QUERY_COHORTS.json') if r['split']=='dev' for d in [72,1152]]
    with ProcessPoolExecutor(max_workers=6) as ex:tab('ig_validation.csv',list(ex.map(one,jobs)))
