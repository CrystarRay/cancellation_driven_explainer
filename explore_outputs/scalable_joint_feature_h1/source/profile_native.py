"""Pilot warm-cost and factual-parity checks on the registered four-event development panels."""
import time

import pandas as pd
import torch

from native_h1 import ROOT, get_context


def main():
    donors=pd.read_csv(ROOT/'tables/donors.csv').query("split=='dev'")
    report=[]
    for query,block in donors.groupby('query'):
        fn=get_context(11,query,block.sort_values('ordinal').event)
        for size in (1,4,16):
            x=fn.x.repeat(size,1)
            x[:,::17]=fn.ref[None,::17]
            tic=time.perf_counter()
            with torch.no_grad():
                fn(x)
                original=float(fn(fn.x[None])[0])
            elapsed=time.perf_counter()-tic
            tic=time.perf_counter(); x.requires_grad_()
            torch.autograd.grad(fn(x).sum(),x)
            report.append(dict(query=query,seed=11,events=fn.level,batch=size,n_updates=fn.n_updates,n_commits=fn.n_commits,
                               factual_error=abs(original-fn.native),forward_batch_plus_factual_seconds=elapsed,
                               gradient_batch_seconds=time.perf_counter()-tic,build_seconds=fn.build_seconds))
    pd.DataFrame(report).to_csv(ROOT/'tables/development_native_profile.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    main()
