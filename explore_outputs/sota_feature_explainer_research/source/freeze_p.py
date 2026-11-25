from state_p import *
def run():
    assert not list((ROOT/'runs/test').glob('*/stats.csv'))
    a=[]
    for p in (ROOT/'runs/dev').glob('*_*'):
        for fn in ['stats.csv','revised.csv']:a.append(pd.read_csv(p/fn))
    z=pd.concat(a);assert len(z.groupby(['query','seed']))==12
    w=z.groupby('method').worst.mean()
    winner='anchored' if w['static']-w.anchored>=.0001 else 'static'
    node('P5','Signed residual matching across three reference worlds improves sparse retention.','SIS, Owen and local gradient','Enumerate surrogate one-for-one exchanges from multiple fixed starts with six hard validations.',f'Static {w["static"]:.6f}; matched greedy portfolio {w.greedy6:.6f}.','Surrogate-optimal masks can miss the target logit after finite replacement.','REFINE','P6')
    node('P6','Native residual feedback corrects surrogate drift.','First-order expansion at a retained mask','Two initial probes and two rounds of two exchanges.',f'Anchored {w.anchored:.6f}; static {w["static"]:.6f}; uncorrected {w.uncorrected:.6f}; relinearized {w.relinearize:.6f}.','Frozen before target interventions. Winner by preregistered rule is '+winner+'.','FREEZE','P7',retry=1)
    write('locks/freeze.json',dict(method=winner,metrics=w.to_dict(),criteria=json.loads((ROOT/'locks/problem.json').read_text()),source={f:sha(ROOT/'source'/f) for f in ['selection_p.py','anchored_p.py','game_p.py','benchmark_p.py','reddit_p.py']},reddit=sha(ROOT/'tables/reddit_queries.csv'),wiki=sha(ROOT/'tables/queries.csv'),scope='complete finite native logit; worst of three references; six candidate masks; fourth untouched until verification'))
if __name__=='__main__':run()
