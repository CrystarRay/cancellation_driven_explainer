"""Locked TGN completion with unchanged-native evaluation and audited derivatives."""
import argparse
import copy
import inspect
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from correction import CorrectedHost, GATE_AUDITS, HERE, VALIDATION
import campaign as c

NativeHost=c.Host


def prepare():
    runs=HERE/'runs'; runs.mkdir(exist_ok=False)
    for dataset in ('wikipedia','reddit'):
        original=VALIDATION/'runs'/f'{dataset}_tgn'
        plan=copy.deepcopy(c.locked(original))
        paths=[HERE/'PROTOCOL.md',HERE/'correction.py',HERE/'test_correction.py',Path(__file__),
               original/'plan.json',original/'qualification.json',Path(inspect.getfile(F))]
        plan['hashes'].update({str(p.resolve()):c.sha256_file(p) for p in paths})
        plan['native_parent_plan']=str(original/'plan.json')
        plan['gradient_definition']='stop q/k derivative only when constant fully-masked float32 addition erased its complete dot product; forward preserved'
        plan['baseline_meaning']='TGN fixed released earlier memory, native forward, corrected masked-row derivatives'
        out=runs/f'{dataset}_tgn'; out.mkdir(); c.write_json(out/'plan.json',plan)
    print('Locked both existing TGN cohorts; no outcome-dependent target selection',flush=True)


def direction_check(gated,a,g,d,label):
    check=c.check_direction(gated,a,g,d,label)
    if not check['passed']:
        checks=[]
        for epsilon in (.00002,.00001):
            fd=(gated.value(a+epsilon*d)-gated.value(a-epsilon*d))/(2*epsilon)
            checks.append({'epsilon':epsilon,'finite_difference':fd,
                'passed':bool(np.isfinite(fd) and abs(fd-check['autograd'])<=check['tolerance'])})
        check['resolution_extension']=checks
        check['passed']=all(v['passed'] for v in checks)
    return check


def qualify(out):
    plan=c.locked(out); host=CorrectedHost(plan['dataset'],'tgn'); rows=[]
    GATE_AUDITS.clear()
    original=json.loads((Path(plan['native_parent_plan']).parent/'qualification.json').read_text())
    start=time.perf_counter()
    for case,old in zip(plan['cases'],original['cases'],strict=True):
        t=host.target(case['target']['event_id']); events=case['events']; n=len(events)
        full=host.logit(t); preserved=host.logit(t,events)
        if full!=old['full_logit']: raise RuntimeError('Native baseline differs from previous uncorrected run')
        points=[('ones',np.ones(n),True)]
        for seed in c.SEEDS:
            a=np.random.default_rng(seed+t.event_id).uniform(.9,1.1,(16,n))[0]
            points.append((f'context_{seed}',a,True))
        points += [(f'ig_{alpha}',np.full(n,alpha),False) for alpha in (1/128,.5,127/128)]
        checks=[]; all_finite=True
        with host.gates(t,events) as gated:
            for index,(label,a,random_check) in enumerate(points):
                value,g=gated.gradient(a); all_finite=all_finite and bool(np.isfinite(g).all())
                if label=='ones':
                    identity=abs(value-full); occurrence=dict(gated.occurrences)
                d=np.zeros(n); d[np.argmax(abs(g))]=1
                checks.append(direction_check(gated,a,g,d,label+'_largest_coordinate'))
                if random_check:
                    d=np.random.default_rng(20261027+t.event_id+2000000+index).normal(size=n); d/=np.linalg.norm(d)
                    checks.append(direction_check(gated,a,g,d,label+'_random'))
            mapping=occurrence=={int(k):v for k,v in case['occurrence_counts'].items()}
            passed=bool(identity<=1e-6 and abs(preserved-full)<=1e-6 and mapping and all_finite and all(x['passed'] for x in checks))
            row={'event_id':t.event_id,'passed':passed,'full_logit':full,'all_one_error':identity,
                'preserved_support_error':abs(preserved-full),'occurrence_mapping_passed':mapping,
                'finite_difference_checks':checks,'gated_forwards':gated.forwards,'backwards':gated.backwards}
        host.check_state(); rows.append(row)
        print(json.dumps({'qualified_query':len(rows),'query':t.event_id,'passed':passed,
                          'failed_directions':sum(not v['passed'] for v in checks)}),flush=True)
    result={'passed':all(r['passed'] for r in rows),'cases':rows,'plan_sha256':c.sha256_file(out/'plan.json'),
        'native_source_unchanged':True,'native_forward_unchanged':True,'gradient_correction':True,
        'max_memory_time':host.max_memory_time,'seconds':time.perf_counter()-start}
    c.write_json(out/'qualification.json',result)
    c.write_json(out/'qualification_forward_audit.json',{'cases':GATE_AUDITS.copy()})
    return result['passed']


def score(out):
    GATE_AUDITS.clear(); c.Host=CorrectedHost
    try: c.score(out)
    finally: c.Host=NativeHost
    c.write_json(out/'scoring_forward_audit.json',{'cases':GATE_AUDITS.copy()})


def run(out):
    if not qualify(out):
        c.write_json(out/'status.json',{'status':'numerical_qualification_failed','scores_evaluated':False})
        print('Qualification failed; descriptive table requires explicit failure-aware runner',flush=True)
        return
    score(out)
    if c.Host is not NativeHost: raise RuntimeError('Correction leaked into evaluation')
    c.evaluate(out); c.audit(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('prepare','run','qualify','score','evaluate','audit'))
    p.add_argument('--dataset',choices=('wikipedia','reddit'))
    a=p.parse_args()
    if a.action=='prepare': prepare()
    else:
        if a.dataset is None: p.error('--dataset required')
        out=HERE/'runs'/f'{a.dataset}_tgn'
        if a.action in ('evaluate','audit'): getattr(c,a.action)(out)
        else: globals()[a.action](out)
