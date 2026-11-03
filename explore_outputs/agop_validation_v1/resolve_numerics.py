"""One disclosed finite-difference resolution extension; preserves original runs."""
import copy
import json
from pathlib import Path
import time

import numpy as np

import campaign as c
from hosts import Host


def resolve(setting):
    original=c.HERE/'runs'/setting; parent=c.locked(original)
    old=json.loads((original/'qualification.json').read_text())
    if old['passed']: raise RuntimeError('Only originally unqualified settings enter resolution')
    out=c.HERE/'runs_resolution_v1'/setting; out.mkdir(parents=True,exist_ok=False)
    plan=copy.deepcopy(parent)
    plan['hashes'].update({str(p.resolve()):c.sha256_file(p) for p in
        (Path(__file__),c.HERE/'RESOLUTION_PROTOCOL.md',original/'plan.json',original/'qualification.json')})
    plan['original_plan']=str(original/'plan.json'); plan['resolution_extension']=True
    c.write_json(out/'plan.json',plan)
    host=Host(plan['dataset'],plan['backbone']); rows=[]
    for case,previous in zip(plan['cases'],old['cases'],strict=True):
        row=copy.deepcopy(previous); row['original_passed']=row['passed']; extension=[]
        failures=[v for v in row['finite_difference_checks'] if not v['passed']]
        if failures:
            target=host.target(case['target']['event_id']); n=len(case['events'])
            with host.gates(target,case['events']) as gated:
                for failed in failures:
                    label=failed['label']
                    if label.startswith('ones_'): a=np.ones(n)
                    else:
                        seed=int(label.split('_')[1]); a=np.random.default_rng(seed+target.event_id).uniform(.9,1.1,(16,n))[0]
                    _,g=gated.gradient(a)
                    if label=='ones_random':
                        d=np.random.default_rng(20261027+target.event_id+2000000).normal(size=n); d/=np.linalg.norm(d)
                    else:
                        d=np.zeros(n); d[np.argmax(abs(g))]=1
                    if abs(float(g@d)-failed['autograd'])>1e-9: raise RuntimeError('Original derivative changed')
                    checks=[]
                    for epsilon in (.00002,.00001):
                        fd=(gated.value(a+epsilon*d)-gated.value(a-epsilon*d))/(2*epsilon)
                        checks.append({'epsilon':epsilon,'finite_difference':fd,
                            'passed':bool(np.isfinite(fd) and abs(fd-failed['autograd'])<=failed['tolerance'])})
                    extension.append({'label':label,'autograd':failed['autograd'],'tolerance':failed['tolerance'],
                        'checks':checks,'passed':all(v['passed'] for v in checks)})
            host.check_state()
        row['resolution_checks']=extension
        row['passed']=bool(row['all_one_error']<=1e-6 and row['preserved_support_error']<=1e-6 and
            row['occurrence_mapping_passed'] and all(v['passed'] for v in extension))
        rows.append(row)
        print(json.dumps({'setting':setting,'query':row['event_id'],'passed':row['passed'],
                          'extension_checks':extension}),flush=True)
    result={'passed':all(r['passed'] for r in rows),'cases':rows,'plan_sha256':c.sha256_file(out/'plan.json'),
        'original_qualification_sha256':c.sha256_file(original/'qualification.json'),
        'native_source_unchanged':True,'numerical_protocol_extension':True,
        'fixed_memory':plan['backbone']=='tgn','max_memory_time':getattr(host,'max_memory_time',None)}
    c.write_json(out/'qualification.json',result)
    del host
    if result['passed']:
        c.score(out); c.evaluate(out); c.audit(out)
    else:
        c.write_json(out/'status.json',{'status':'numerical_qualification_failed_after_resolution_extension',
            'scores_evaluated':False,'qualification_sha256':c.sha256_file(out/'qualification.json')})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--setting',required=True,choices=('wikipedia_tgat','wikipedia_tgn','reddit_tgn'))
    resolve(p.parse_args().setting)
