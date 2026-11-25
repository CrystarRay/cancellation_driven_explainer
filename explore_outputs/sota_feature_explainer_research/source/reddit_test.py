from reddit_p import *
import benchmark_p,anchored_p
def run():
    assert (ROOT/'locks/freeze.json').exists()
    for row in pd.read_csv(ROOT/'tables/reddit_queries.csv').to_dict('records'):
        q=row['query'];p=ROOT/'runs/reddit'/str(q);p.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter();fn=RedditRows(row);build=time.perf_counter()-start
        check=fn.verify();write(p/'native.json',dict(**check,setup=build,donors=fn.events))
        ctx=lambda:Game(fn,fn.cols,fn.references)
        benchmark_p.do(q,0,'reddit',ctx(),p);anchored_p.run(q,0,'reddit',ctx(),p)
if __name__=='__main__':run()
