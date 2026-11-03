import csv
import json
import resource
import time
import numpy as np
import torch
from core import HERE,PARENT,Host,verify,write,kl_from_logits


def main():
    verify('SOURCE_LOCK.json');verify('FIT_SOURCE_LOCK.json');verify('SELECTION_LOCK.json')
    started=time.perf_counter();groups=json.loads((HERE/'CASES.json').read_text())['groups']
    rows=[];audits=[];distinct=0
    with torch.no_grad():
        for group in groups:
            h=Host(PARENT/'frozen_model.pth',stop=group['stop'])
            for case in group['cases']:
                selected=json.loads((HERE/'selections'/f"{case['id']}.json").read_text())
                geom=json.loads((HERE/'geometry'/f"{case['id']}.json").read_text())
                zref=selected['original_logit'];pref=float(np.exp(-np.logaddexp(0.,-zref)))
                cache={}
                for method,budgets in selected['methods'].items():
                    for budget,selection in budgets.items():
                        kept=tuple(sorted(selection['events']))
                        if kept not in cache:
                            memory=h.replay_selected(kept,native=True)
                            official=float(h.logit(case,memory))
                            with h.selected_neighbors(kept):strict=float(h.logit(case,memory))
                            cache[kept]={'strict':strict,'official_memory_only':official};distinct+=1
                            if method=='mean_residual' and int(budget)==3:
                                fast=h.replay_selected(kept)
                                error=float((memory-fast).abs().max());assert error==0.
                                audits.append({'case':case['id'],'native_fast_error':error})
                        for protocol,z in cache[kept].items():
                            p=float(np.exp(-np.logaddexp(0.,-z)))
                            prediction=selection['predicted_logit']
                            rows.append({'case':case['id'],'stop':group['stop'],'source':case['source'],
                                'method':method,'budget':int(budget),'protocol':protocol,'candidate_count':selected['candidate_count'],
                                'retained_count':len(kept),'retained_fraction':len(kept)/selected['candidate_count'],
                                'original_logit':zref,'selected_logit':z,'original_probability':pref,'selected_probability':p,
                                'probability_difference':abs(p-pref),'kl':float(kl_from_logits(zref,z)),
                                'logit_difference':abs(z-zref),'predicted_logit':prediction,
                                'surrogate_logit_error':abs(prediction-z) if prediction is not None else None,
                                'target_gradient_capture':geom['target_capture'].get(method),
                                'selected_events':json.dumps(kept)})
                print(json.dumps({'stage':'evaluate','case':case['id'],'distinct_histories':len(cache),
                                  'seconds':time.perf_counter()-started}),flush=True)
    assert len(rows)==6600,len(rows)
    with (HERE/'full_table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert all(np.isfinite([row['probability_difference'],row['kl'],row['logit_difference']]).all() for row in rows)
    write(HERE/'EVALUATION_AUDIT.json',{'rows':len(rows),'distinct_native_histories':distinct,
          'all_selected_histories_use_complete_native_forward':True,'native_fast_checks':audits,
          'seconds':time.perf_counter()-started,'max_rss_gib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20})
    verify('SELECTION_LOCK.json')


if __name__=='__main__':main()
