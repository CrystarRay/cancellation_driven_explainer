"""Prospective locked four-setting validation, including numerical failure retention."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from hosts import Host, ROOT, ASSETS, TGN_SOURCE, PARENT
sys.path.insert(0, str(PARENT / 'fresh_v1'))
from run_fresh import recovered_ids
from run import spearman, sha256_file, write_json

SEEDS = (20261027, 20261037, 20261047)


def prepare():
    runs = HERE / 'runs'; runs.mkdir(exist_ok=False)
    listed = subprocess.check_output(['rg','--files','explore_outputs','benchmark','-g','*plan*.json',
        '-g','*selection*.json','-g','*target*.json','-g','*manifest*.json'],cwd=ROOT,text=True).splitlines()
    excluded = {141726,605202}; inventory=[]
    for relative in sorted(listed):
        path = ROOT / relative
        if HERE in path.parents: continue
        ids = recovered_ids(json.loads(path.read_text())); excluded.update(ids)
        inventory.append({'path':str(path),'sha256':sha256_file(path),'recovered_id_count':len(ids)})
    manifest={'files':inventory,'excluded_ids':sorted(excluded),'parser_scope':'run_fresh.recovered_ids; no global untouched claim'}
    write_json(HERE / 'target_inventory.json',manifest)
    tracked = [HERE/'hosts.py',Path(__file__),HERE/'PROTOCOL.md',PARENT/'gates.py',PARENT/'run.py',
               PARENT/'fresh_v1/run_fresh.py',PARENT.parent/'agop_event_selection_v1/experiment.py',
               HERE/'target_inventory.json']
    tracked += list((ROOT/'src/sampling_cliff').glob('*.py'))
    tracked += list((ROOT/'vendor/qiea/TGNNmodels/xgraph/models/ext/tgat').rglob('*.py'))
    tracked += list((TGN_SOURCE/'tgnnexplainer/xgraph/models/ext/tgn').rglob('*.py'))
    tracked += [ROOT/'configs/wikipedia.yaml',ROOT/'configs/reddit_batch.yaml']
    hashes={str(p.resolve()):sha256_file(p) for p in tracked}
    hashes.update({r['path']:r['sha256'] for r in inventory})
    for dataset in ('wikipedia','reddit'):
        hosts={b:Host(dataset,b) for b in ('tgat','tgn')}
        data=hosts['tgat'].data; first=int(len(data.events)*.85)+1
        eligible=np.array([e for e in range(first,len(data.events)+1) if e not in excluded])
        pool=np.random.default_rng(20261030).choice(eligible,size=200,replace=False)
        cases={b:[] for b in hosts}; skipped=[]
        for eid in pool:
            traces={b:h.trace(h.target(int(eid))) for b,h in hosts.items()}
            if any(len({r.event_id for r in trace if r.depth==1})<8 for trace in traces.values()):
                skipped.append(int(eid)); continue
            if any(len({r.event_id for r in trace})>240 for trace in traces.values()):
                raise RuntimeError('Candidate budget exceeded')
            for b,trace in traces.items():
                cases[b].append({'target':asdict(hosts[b].target(int(eid))),
                    'events':sorted({r.event_id for r in trace}),
                    'occurrence_counts':dict(Counter(r.event_id for r in trace))})
            if len(cases['tgat'])==20: break
        if len(cases['tgat'])!=20: raise RuntimeError('Insufficient structural candidates')
        for b,h in hosts.items():
            out=runs/f'{dataset}_{b}'; out.mkdir()
            assets={name:{'path':h.config['paths'][name],'sha256':sha256_file(h.config['paths'][name])}
                    for name in ('events','node_features','edge_features','checkpoint')}
            write_json(out/'plan.json',{'dataset':dataset,'backbone':b,'cases':cases[b],
                'hashes':hashes,'assets':assets,'target_seed':20261030,'context_seeds':list(SEEDS),
                'candidate_stream':pool.tolist(),'structurally_skipped':skipped,
                'max_memory_time':getattr(h,'max_memory_time',None),
                'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__}})
        print(json.dumps({'dataset':dataset,'targets':[c['target']['event_id'] for c in cases['tgat']],
            'candidates':{b:[len(c['events']) for c in cs] for b,cs in cases.items()}}),flush=True)
        del hosts


def locked(out):
    plan=json.loads((out/'plan.json').read_text())
    for path,digest in plan['hashes'].items():
        if sha256_file(path)!=digest: raise RuntimeError(f'Locked source changed: {path}')
    for a in plan['assets'].values():
        if sha256_file(a['path'])!=a['sha256']: raise RuntimeError('Locked asset changed')
    return plan


def check_direction(gated,a,gradient,direction,label):
    expected=float(gradient@direction); tolerance=.005+.05*abs(expected)
    fd=(gated.value(a+.001*direction)-gated.value(a-.001*direction))/.002
    passed=bool(np.isfinite(fd) and abs(fd-expected)<=tolerance); refined=[]
    if not passed:
        for epsilon in (.0001,.00003):
            observed=(gated.value(a+epsilon*direction)-gated.value(a-epsilon*direction))/(2*epsilon)
            refined.append({'epsilon':epsilon,'finite_difference':observed,
                'passed':bool(np.isfinite(observed) and abs(observed-expected)<=tolerance)})
        passed=all(r['passed'] for r in refined)
    return {'label':label,'autograd':expected,'finite_difference':fd,'tolerance':tolerance,
            'refinements':refined,'passed':passed}


def qualify(out):
    plan=locked(out); host=Host(plan['dataset'],plan['backbone']); rows=[]
    for case in plan['cases']:
        target=host.target(case['target']['event_id']); events=case['events']; n=len(events)
        full=host.logit(target); preserved=host.logit(target,events)
        with host.gates(target,events) as gated:
            value,gradient=gated.gradient(np.ones(n)); occurrences=dict(gated.occurrences)
            direction=np.random.default_rng(20261027+target.event_id+2000000).normal(size=n)
            direction/=np.linalg.norm(direction)
            unit=np.zeros(n); unit[np.argmax(abs(gradient))]=1
            checks=[check_direction(gated,np.ones(n),gradient,d,'ones_'+label)
                    for d,label in ((unit,'largest_coordinate'),(direction,'random'))]
            for seed in SEEDS:
                a=np.random.default_rng(seed+target.event_id).uniform(.9,1.1,(16,n))[0]
                _,g=gated.gradient(a); d=np.zeros(n); d[np.argmax(abs(g))]=1
                checks.append(check_direction(gated,a,g,d,f'context_{seed}_largest_coordinate'))
            identity=abs(value-full)<=1e-6 and abs(preserved-full)<=1e-6
            mapping=occurrences=={int(k):v for k,v in case['occurrence_counts'].items()}
            row={'event_id':target.event_id,'full_logit':full,'all_one_error':abs(value-full),
                'preserved_support_error':abs(preserved-full),'occurrence_mapping_passed':mapping,
                'finite_difference_checks':checks,'gated_forwards':gated.forwards,'backwards':gated.backwards,
                'passed':bool(identity and mapping and np.isfinite(gradient).all() and all(c['passed'] for c in checks))}
        host.check_state(); rows.append(row)
        print(json.dumps({'qualified_query':len(rows),'query':target.event_id,'passed':row['passed'],
                          'failed_directions':sum(not c['passed'] for c in checks)}),flush=True)
    result={'passed':all(r['passed'] for r in rows),'cases':rows,'plan_sha256':sha256_file(out/'plan.json'),
            'native_source_unchanged':True,'fixed_memory':host.backbone=='tgn',
            'max_memory_time':getattr(host,'max_memory_time',None)}
    write_json(out/'qualification.json',result)
    return result['passed']


def score(out):
    plan=locked(out); qualification=json.loads((out/'qualification.json').read_text())
    if not qualification['passed']: raise RuntimeError('Unqualified setting; retain failures, no score claims')
    host=Host(plan['dataset'],plan['backbone']); rows=[]; start=time.perf_counter()
    directory=out/'scores'; directory.mkdir(exist_ok=False)
    for case in plan['cases']:
        if time.perf_counter()-start>1800: raise RuntimeError('Scoring budget exceeded')
        t=host.target(case['target']['event_id']); events=case['events']; n=len(events)
        full=host.logit(t); attention=host.attention(events); timings={}
        with host.gates(t,events) as gated:
            t0=time.perf_counter(); value,g=gated.gradient(np.ones(n)); timings['gradient']=time.perf_counter()-t0
            scores={'gradient':[abs(g).tolist()]}; contexts=[]; gradients=[]
            for seed in SEEDS:
                a=np.random.default_rng(seed+t.event_id).uniform(.9,1.1,(16,n))
                t0=time.perf_counter(); gs=np.array([gated.gradient(x)[1] for x in a])
                timings[f'16_context_gradients_{seed}']=time.perf_counter()-t0
                t0=time.perf_counter(); matrix=gs.T@gs/16; eig,vec=np.linalg.eigh(matrix)
                rank2=(vec[:,-2:]**2)@np.maximum(eig[-2:],0)
                timings[f'agop_matrix_eigendecomposition_{seed}']=time.perf_counter()-t0
                for name,v in [('mean_gradient',abs(gs.mean(0))),('mean_abs_gradient',abs(gs).mean(0)),
                               ('agop_diagonal',(gs**2).mean(0)),('agop_rank2',rank2)]:
                    scores.setdefault(name,[]).append(v.tolist())
                contexts.append(a.tolist()); gradients.append(gs.tolist())
            t0=time.perf_counter(); ig=np.array([gated.gradient(np.full(n,(i+.5)/64))[1] for i in range(64)]).mean(0)
            zero=gated.value(np.zeros(n)); timings['integrated_gradients']=time.perf_counter()-t0
            scores.update(integrated_gradients=[abs(ig).tolist()],attention_sum=[attention.tolist()],
                recent=[[float(host.data.events.iloc[e-1]['ts']) for e in events]],
                random=np.random.default_rng(20261027+t.event_id+1000000).uniform(size=(32,n)).tolist())
            if any(not np.isfinite(v).all() for v in map(np.asarray,scores.values())):
                raise RuntimeError('Nonfinite attribution')
            if abs(value-full)>1e-6: raise RuntimeError('Identity changed after qualification')
            row={'event_id':t.event_id,'events':events,'full_logit':full,'scores':scores,'gradient':g.tolist(),
                'contexts':contexts,'context_gradients':gradients,'ig_signed':ig.tolist(),'ig_zero_logit':zero,
                'ig_completeness_error':float(ig.sum()-(full-zero)), 'timings':timings,
                'gated_forwards':gated.forwards,'backwards':gated.backwards}
        host.check_state(); write_json(directory/f'{t.event_id}.json',row); rows.append(row)
        print(json.dumps({'scored':len(rows),'query':t.event_id,'events':n}),flush=True)
    write_json(out/'scores.json',{'cases':rows,'plan_sha256':sha256_file(out/'plan.json'),
        'qualification_sha256':sha256_file(out/'qualification.json'),'seconds':time.perf_counter()-start})


def evaluate(out):
    plan=locked(out); scored=json.loads((out/'scores.json').read_text())
    if scored['plan_sha256']!=sha256_file(out/'plan.json'): raise RuntimeError('Plan changed')
    if (out/'evaluation.json').exists(): raise FileExistsError('Preserve existing evaluation')
    host=Host(plan['dataset'],plan['backbone']); rows=[]; calls=0; start=time.perf_counter()
    for case,old in zip(plan['cases'],scored['cases'],strict=True):
        t=host.target(old['event_id']); events=case['events']; support=set(events); cache={}
        if events!=old['events'] or t.event_id!=case['target']['event_id']: raise RuntimeError('Candidate mismatch')
        def native(deleted):
            nonlocal calls
            key=tuple(sorted(deleted))
            if key not in cache:
                if calls>=10000 or time.perf_counter()-start>1800: raise RuntimeError('Native evaluation budget exceeded')
                cache[key]=host.logit(t,support-set(key)); calls+=1
            return cache[key]
        full=native(())
        if abs(full-old['full_logit'])>1e-6: raise RuntimeError('Full-support identity')
        effects=np.array([full-native((e,)) for e in events]); metrics=[]
        for name,reps in old['scores'].items():
            correlations=[spearman(v,abs(effects)) for v in reps]; valid=[v for v in correlations if v is not None]
            curves=[]
            for fraction in (.1,.25,.5):
                count=max(1,int(np.ceil(fraction*len(events)))); selections=[]
                for values in reps:
                    order=sorted(range(len(events)),key=lambda i:(-values[i],events[i]))
                    chosen=[events[i] for i in order[:count]]; value=native(chosen)
                    selections.append({'deleted':chosen,'logit':value,'absolute_change':abs(full-value)})
                curves.append({'fraction':fraction,'count':count,'selections':selections,
                    'mean_absolute_change':float(np.mean([s['absolute_change'] for s in selections]))})
            metrics.append({'method':name,'spearman':float(np.mean(valid)) if valid else None,
                'spearman_repetitions':correlations,'undefined_correlations':len(reps)-len(valid),'curves':curves})
        host.check_state(); rows.append({'event_id':t.event_id,'events':events,'full_logit':full,
            'single_signed_effects':effects.tolist(),'metrics':metrics,
            'native_sets':[{'deleted':list(k),'logit':v} for k,v in cache.items()]})
        print(json.dumps({'evaluated':len(rows),'query':t.event_id,'native_calls':calls}),flush=True)
    write_json(out/'evaluation.json',{'cases':rows,'native_calls':calls,'seconds':time.perf_counter()-start,
        'scores_sha256':sha256_file(out/'scores.json'),'plan_sha256':sha256_file(out/'plan.json')})


def audit(out):
    plan=locked(out); result=json.loads((out/'evaluation.json').read_text())
    if result['scores_sha256']!=sha256_file(out/'scores.json'): raise RuntimeError('Scores changed')
    host=Host(plan['dataset'],plan['backbone']); maximum=0.; calls=0; selection_checks=0
    scored=json.loads((out/'scores.json').read_text())
    for case,old in zip(result['cases'],scored['cases'],strict=True):
        t=host.target(case['event_id']); support=set(case['events']); effects=abs(np.array(case['single_signed_effects']))
        for row in case['native_sets']:
            if not set(row['deleted'])<=support: raise RuntimeError('Deletion outside history')
            value=host.logit(t,support-set(row['deleted'])); calls+=1
            maximum=max(maximum,abs(value-row['logit']))
        for metric in case['metrics']:
            reps=old['scores'][metric['method']]
            expected_corr=[spearman(v,effects) for v in reps]
            if expected_corr!=metric['spearman_repetitions']: raise RuntimeError('Correlation computation changed')
            for curve in metric['curves']:
                for values,selection in zip(reps,curve['selections'],strict=True):
                    order=sorted(range(len(case['events'])),key=lambda i:(-values[i],case['events'][i]))
                    expected=[case['events'][i] for i in order[:curve['count']]]
                    if selection['deleted']!=expected or len(expected)!=max(1,int(np.ceil(curve['fraction']*len(support)))):
                        raise RuntimeError('Ranking or cardinality mismatch')
                    selection_checks+=1
        host.check_state()
    report={'passed':maximum<=1e-6,'max_logit_error':maximum,'native_forward_calls':calls,
        'selection_checks':selection_checks,'evaluation_sha256':sha256_file(out/'evaluation.json'),
        'separately_loaded_model':True,'state_checks_passed':True}
    write_json(out/'audit.json',report)
    if not report['passed']: raise RuntimeError('Independent replay failed')
    print(json.dumps(report),flush=True)


def run(out):
    if qualify(out):
        score(out); evaluate(out); audit(out)
    else:
        write_json(out/'status.json',{'status':'numerical_qualification_failed',
            'scores_evaluated':False,'qualification_sha256':sha256_file(out/'qualification.json')})
        print(json.dumps({'setting':out.name,'status':'numerical_qualification_failed'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('prepare','run','qualify','score','evaluate','audit'))
    p.add_argument('--setting'); args=p.parse_args()
    if args.action=='prepare': prepare()
    else:
        if args.setting not in ('wikipedia_tgat','wikipedia_tgn','reddit_tgat','reddit_tgn'): p.error('Invalid setting')
        globals()[args.action](HERE/'runs'/args.setting)
