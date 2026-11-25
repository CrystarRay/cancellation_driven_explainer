"""Only development records can be opened by this decision script."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def collect(phase,file):
    paths=sorted((ROOT/'runs/dev').glob(f'seed*/*/{phase}/L2/{file}.csv'))
    assert len(paths)==24
    result=[]
    for p in paths:
        result.append(pd.read_csv(p).assign(query=int(p.parents[2].name),seed=int(p.parents[3].name[4:])))
    return pd.concat(result,ignore_index=True)
def main():
    f=pd.concat([collect(p,'fidelity') for p in ('base','v1')]).groupby('method')[['comp','suff','matched']].mean()
    c=pd.concat([collect(p,'cost') for p in ('base','v1')]);f['online_ms']=1000*c[c.state=='original'].groupby('method').seconds.mean()
    ev=pd.concat([collect(p,'event_totals') for p in ('base','v1')])
    ev['deviation']=abs(ev.attribution_total-ev.event_owen_total);f['event_sum_mae']=ev.groupby('method').deviation.mean()
    f.to_csv(ROOT/'development_screen.csv')
    d=f.loc['v1']-f.loc['ig16']
    speed=f.loc['ig16','online_ms']/f.loc['v1','online_ms']
    passed=bool(d.comp>=-.005 and d.suff<=.005 and (d.comp>=.005 or d.suff<=-.005 or speed>=2) and ev[ev.method=='v1'].deviation.max()<1e-9)
    print(f.round(6).to_string(),flush=True)
    print('V1 passes?',passed,'speed ratio',speed,flush=True)
    if passed:
        info=dict(selected='v1',reason='Passed preregistered development co-primary screen and event efficiency check.',removal_difference=d.comp,retention_error_difference=d.suff,speed_ratio=speed,primary='Two-event cell-level faithfulness across k=4,8,16,32',
                  procedure_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['cohort.csv','BENCHMARK_PROTOCOL.md','RESEARCH_HYPOTHESES.md','METHOD_V1.md','EXACT_SUBGAME_PROTOCOL.md','source/revisions.py']})
        (ROOT/'candidate_lock.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':main()
