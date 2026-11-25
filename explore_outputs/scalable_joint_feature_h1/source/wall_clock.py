"""Measure two fresh single-worker request services, including process startup."""
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
def child(service):
    import torch
    from workload import panels
    if service=='exact':
        from cached_cost import profile
        serve=lambda q,s:profile(('test',q,s))
    else:
        from singleton_serving import serve as estimate
        serve=lambda q,s:estimate((q,s))
    torch.set_num_threads(1)
    count=0
    for s in (11,29,47):
        for q in sorted({p['query'] for p in panels('test')}):
            count+=serve(q,s)['requests']
    print(json.dumps(dict(requests=count,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
def main():
    if len(sys.argv)>1:
        child(sys.argv[1])
        return
    results=[]
    for service in ('exact','singletons'):
        start=time.perf_counter()
        output=subprocess.run([sys.executable,__file__,service],capture_output=True,text=True,check=True)
        result=json.loads(output.stdout.strip().splitlines()[-1])
        elapsed=time.perf_counter()-start;result.update(method=service,elapsed_s=elapsed)
        results.append(result);print(service,elapsed,flush=True)
    (ROOT/'tables/serving_wall_clock.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
