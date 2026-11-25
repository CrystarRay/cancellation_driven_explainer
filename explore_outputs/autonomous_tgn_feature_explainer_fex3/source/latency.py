"""Post-lock, single-thread warm timings at the first four held-out target contexts."""
import sys,time
import numpy as np,pandas as pd
from run import Calls,ROOT,path_slopes
from model_data import load_context
from revisions import corrected_midpoint
def main(seed):
    rows=[]
    for query in pd.read_csv(ROOT/'cohort.csv').query('split=="test"').sort_values('batch')['query'][:4]:
        fn=load_context(seed,query,2);x=fn.x.numpy();r=fn.ref.numpy();op=Calls(fn)
        methods={'midpoint':lambda:op.grad((x+r)/2)[0]*(x-r),'ig16':lambda:path_slopes(op,r,x,16)*(x-r),'v1':lambda:corrected_midpoint(op,x,r)}
        for f in methods.values():f()
        for i in range(4):
            for m in np.roll(list(methods),i):
                t=time.perf_counter();methods[m]();rows.append(dict(query=query,seed=seed,trial=i,method=m,milliseconds=1000*(time.perf_counter()-t)))
    pd.DataFrame(rows).to_csv(ROOT/'tables'/f'latency{seed}.csv',index=False)
if __name__=='__main__':main(int(sys.argv[1]))
