"""Freeze external selections, score with the prior cache, audit native replay."""
import csv
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from scipy.special import expit
import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'agop_memory_event_bridge_v1'
sys.path.insert(0,str(PARENT))
from bridge import Pilot, read, write, sha

METHODS={'mem':'memexplainer_host_adapted','tempme':'tempme_adapted_smalltrain',
         'tgnn':'tgnnexplainer_mcts_replay','tgnn_kl':'tgnnexplainer_mcts_kl_adapted'}

def main():
    torch.set_num_threads(1)
    fixture=read(HERE/'FIXTURE.json'); cases=fixture['cases']
    files={}
    for folder,method in METHODS.items():
        rows=[]
        for path in sorted((HERE/folder).glob('*.json')):
            obj=read(path)
            if isinstance(obj,dict) and obj.get('method')==method:
                rows.append((path,obj))
        assert len(rows)==20,(folder,len(rows))
        bycase={row['case']['id']:(path,row) for path,row in rows}
        for case in cases:
            path,obj=bycase[case['id']]
            assert obj['case']==case
            for k in (2,4,6):
                kept=obj['selections'][str(k)]
                assert len(set(kept))==k and set(kept)<=set(case['events'])
            files[str(path.relative_to(HERE))]=sha(path)
    # This is written before the first exhaustive outcome array is opened.
    write(HERE/'SELECTION_LOCK.json',files)
    source_lock={str(x.relative_to(HERE)):sha(x) for x in HERE.glob('*.py')}
    write(HERE/'SOURCE_LOCK.json',source_lock)
    for path,expected in read(HERE/'PARENT_LOCK.json').items():
        assert sha(PARENT/path)==expected,path
    p=Pilot(); rows=[]; checks=[]; visit_checks=0; native_runs=0
    start=time.perf_counter()
    for case,original in zip(cases,fixture['logits']):
        cache=np.load(PARENT/'evaluation'/f"{case['id']}.npz")['logits']
        assert float(cache[0])==original
        masks={}
        for folder,method in METHODS.items():
            filename=(case['id'] if folder in ('mem','tempme') else f"{case['source']}_{case['destination']}")+'.json'
            obj=read(HERE/folder/filename)
            if 'visited' in obj:
                for visited in obj['visited']:
                    mask=sum(1<<i for i,e in enumerate(case['events']) if e not in visited['retained'])
                    assert visited['logit']==float(cache[mask])
                    visit_checks+=1
            for k in (2,4,6):
                kept=obj['selections'][str(k)]
                mask=sum(1<<i for i,e in enumerate(case['events']) if e not in kept)
                masks[mask]=kept
                z=float(cache[mask]); prob=abs(expit(z)-expit(original))
                kl=max(0.,np.logaddexp(0.,z)-np.logaddexp(0.,original)-expit(original)*(z-original))
                rows.append({'query':case['id'],'anchor':case['anchor'],'partner_kind':case['partner_kind'],
                    'method':method,'retained':k,'removed_mask':mask,'retained_events':','.join(map(str,kept)),
                    'probability_difference':float(prob),'kl':float(kl),'absolute_logit_change':abs(z-original)})
        for mask,kept in masks.items():
            dropped=sorted(set(case['events'])-set(kept))
            native=float(p.value(case,p.state(dropped,native=True),dropped))
            assert native==float(cache[mask]),(case['id'],mask,native,cache[mask])
            checks.append({'query':case['id'],'mask':mask,'error':native-float(cache[mask])})
            native_runs+=1
        print(json.dumps({'query':case['id'],'native_replays':len(masks),'seconds':time.perf_counter()-start}),flush=True)
    external=pd.DataFrame(rows)
    external.to_csv(HERE/'external_table.csv',index=False)
    full=pd.concat([pd.read_csv(PARENT/'full_table.csv'),external],ignore_index=True)
    full.to_csv(HERE/'full_table.csv',index=False)
    metrics=['probability_difference','kl','absolute_logit_change']
    aggregate=full.groupby(['method','retained'])[metrics].mean().reset_index()
    aggregate.to_csv(HERE/'aggregate_table.csv',index=False)
    contrasts=[]
    for budget in (2,4,6):
        frame=full[full.retained==budget]
        agop=frame[frame.method=='agop_rank8'].set_index('query')
        for method in METHODS.values():
            other=frame[frame.method==method].set_index('query').loc[agop.index]
            delta=agop.probability_difference-other.probability_difference
            contrasts.append({'method':method,'retained':budget,'agop_wins':int((delta< -1e-12).sum()),
                'ties':int((abs(delta)<=1e-12).sum()),'agop_losses':int((delta>1e-12).sum()),
                'mean_agop_minus_other':float(delta.mean())})
    pd.DataFrame(contrasts).to_csv(HERE/'paired_contrasts.csv',index=False)
    write(HERE/'EVALUATION_AUDIT.json',{'passed':True,'native_runs':native_runs,
          'visited_outcome_checks':visit_checks,'native_checks':checks,
          'seconds':time.perf_counter()-start,'calls':dict(p.counts)})
    print(aggregate[aggregate.retained==4].to_string(index=False),flush=True)

if __name__=='__main__': main()
