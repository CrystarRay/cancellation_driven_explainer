"""One fresh process per cell, including Python import, checkpoint load and native output."""
from pathlib import Path
import subprocess,time,json,sys
from concurrent.futures import ThreadPoolExecutor
root=Path(__file__).resolve().parents[1]
def measure(task):
    ds,m,s=task;q=next(r for r in json.loads((root/f'configs/{ds}_cohort.json').read_text()) if r['split']=='test')['query'];d=96 if ds=='uci' else 1152
    t=time.perf_counter();raw=subprocess.check_output([str(root/'run.sh'),'source/interface.py',ds,m,str(s),str(q),str(d),'8']);elapsed=time.perf_counter()-t;a=json.loads(raw);prior=json.loads((root/f'tables/example_{ds}_{m}_{s}.json').read_text())
    assert a['selected_features']==prior['selected_features'] and a['keep']==prior['keep']
    return dict(dataset=ds,model=m,seed=s,query=q,d=d,k=8,seconds=elapsed,peak_mib=a['process_peak_kib']/1024)
if __name__=='__main__':
    tasks=[(ds,m,s) for ds in ('wiki','reddit','uci') for m in ('TGN','TGAT') for s in ([11,29,47] if (ds,m)==('wiki','TGN') else [7821 if ds=='uci' else 0])]
    with ThreadPoolExecutor(4) as executor:r=list(executor.map(measure,tasks))
    (root/'tables/process_cold.json').write_text(json.dumps(r,indent=2)+'\n')
