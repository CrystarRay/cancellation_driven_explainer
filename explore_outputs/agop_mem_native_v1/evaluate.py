import csv
import json
import time
import numpy as np
import torch
from native import HERE, Host, write, sha
from selection import kl_from_logits


def main():
    lock=json.loads((HERE/'SELECTION_LOCK.json').read_text())
    assert all(sha(HERE/'selections'/name)==digest for name,digest in lock['selections'].items())
    assert sha(HERE/'PROTOCOL.md')==lock['protocol_sha256']
    plan=json.loads((HERE/'CASES.json').read_text())
    h=Host(HERE/'frozen_model.pth',stop=plan['stop'])
    rows=[]; audits=[]; distinct=0
    started=time.perf_counter()
    with torch.no_grad():
        for ci,case in enumerate(plan['cases']):
            fit=json.loads((HERE/'selections'/f"{case['id']}.json").read_text())
            zref=fit['native_logit'];pref=float(np.exp(-np.logaddexp(0.,-zref)))
            cache={}
            for method,selections in fit['methods'].items():
                for budget,selection in selections.items():
                    kept=tuple(selection['events'])
                    if kept not in cache:
                        # Complete unmodified native forward/update for EVERY
                        # evaluated retained history, not the fit shortcut.
                        memory=h.replay_selected(kept,native=True)
                        official=float(h.logit(case,memory))
                        with h.selected_neighbors(kept):
                            strict=float(h.logit(case,memory))
                        cache[kept]={'strict':strict,'official_memory_only':official}
                        distinct+=1
                        if ci<3 and int(budget)==3:
                            fast=h.replay_selected(kept,native=False)
                            error=float((memory-fast).abs().max())
                            assert error==0.,error
                            audits.append({'case':case['id'],'events':kept,'native_shortcut_memory_error':error})
                    for protocol,z in cache[kept].items():
                        p=float(np.exp(-np.logaddexp(0.,-z)))
                        rows.append({'case':case['id'],'method':method,'protocol':protocol,'budget':int(budget),
                            'actual_count':len(kept),'candidate_count':len(fit['candidate_events']),
                            'retained_fraction':len(kept)/max(1,len(fit['candidate_events'])),
                            'original_logit':zref,'selected_logit':z,'original_probability':pref,'selected_probability':p,
                            'probability_difference':abs(p-pref),'kl':float(kl_from_logits(zref,z)),
                            'logit_difference':abs(z-zref),'selected_events':json.dumps(kept)})
            print(json.dumps({'stage':'evaluation','id':case['id'],'distinct_histories':len(cache),
                              'seconds':time.perf_counter()-started}),flush=True)
    with (HERE/'full_table.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    assert len(rows)==1000
    write(HERE/'EVALUATION_AUDIT.json',{'rows':len(rows),'native_histories':distinct,'shortcut_checks':audits,
        'seconds':time.perf_counter()-started,'all_evaluations_used_full_native_state_update':True})

if __name__=='__main__': main()
