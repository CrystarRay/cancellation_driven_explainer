"""Independent recruitment-ledger, native matching, raw-effect and bootstrap audit."""
from datetime import datetime
import gzip
import hashlib
import importlib.util
from pathlib import Path
import json

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_balance_support'


def load(path):return json.loads(path.read_text())


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def previous_metadata(source):
    contexts=set(source.get('excluded_contexts',[]));targets=set(source.get('excluded_targets',[]))
    for key in ('selected','cases','case_rows','development','replication','holdout','probes'):
        rows=source.get(key,[])
        if not isinstance(rows,list):continue
        for row in rows:
            if not isinstance(row,dict):continue
            p=row.get('probe',row)
            if 'context_node' in p:contexts.add(int(p['context_node']))
            target=p.get('target',{})
            t=p.get('target_event_id',target.get('event_id') if isinstance(target,dict) else None)
            if t is not None:targets.add(int(t))
    return contexts,targets


def mean_ci(values):
    if not values:return {'mean':None,'bootstrap_95_interval':None,'query_count':0}
    x=np.asarray(values,dtype=float)
    draw=np.random.default_rng(20261015).integers(len(x),size=(10000,len(x)))
    return {'mean':float(x.mean()),'bootstrap_95_interval':np.quantile(x[draw].mean(1),[.025,.975]).tolist(),'query_count':len(x)}


def cancellation(terms,paths):
    endpoints=[float(sum(t for t,p in zip(terms,paths) if p['group']//2==s)) for s in (0,1)]
    budget=sum(map(abs,endpoints))
    return endpoints,(budget-abs(sum(endpoints)))/budget if budget else 0.


def main():
    from sampling_cliff.history_prediction import _load,_probe
    from sampling_cliff.gate_clock import GateClockFinder,capture_gate
    spec=importlib.util.spec_from_file_location('previous_independent_audit',BASE/'runs/tgat_balance_intervention/audit.py')
    independent=importlib.util.module_from_spec(spec);spec.loader.exec_module(independent)
    locked=load(RESULTS/'tgat_balance_support_lock.json')
    assert locked['protocol_sha256']==sha(BASE/'PREREG_TGAT_BALANCE_SUPPORT.md')
    result={'status':'PASS','script_sha256':sha(Path(__file__)),'lock_sha256':sha(RESULTS/'tgat_balance_support_lock.json'),'datasets':{}}
    analysis={'proceed_to_outcomes':locked['proceed_to_outcomes'],'datasets':{}}
    for dataset in ('wikipedia','reddit'):
        path=RESULTS/f'{dataset}_balance_support_plans.json';source=load(path)
        assert sha(path)==locked['datasets'][dataset]['plans_sha256']
        for relative,digest in source['provenance'].items():assert sha(ROOT/relative)==digest,relative
        q=load(RESULTS/f'{dataset}_balance_support_queue.json')
        selection=load(RESULTS/f'{dataset}_balance_support_selection.json')
        ledger=RESULTS/f'{dataset}_balance_support_screened.jsonl.gz'
        assert sha(ledger)==source['ledger_sha256']==selection['ledger_sha256']
        assert sha(RESULTS/f'{dataset}_balance_support_queue.json')==source['queue_sha256']==selection['queue_sha256']
        contexts=set();targets=set()
        for relative,digest in q['prior_inventory_sha256'].items():
            assert sha(ROOT/relative)==digest
            c,t=previous_metadata(load(ROOT/relative));contexts|=c;targets|=t
        assert contexts==set(q['excluded_contexts']) and targets==set(q['excluded_targets'])
        assert contexts==set(selection['excluded_contexts']) and targets==set(selection['excluded_targets'])
        queue=q['queue'];seed=q['selection_manifest']['seed']
        hashes=[hashlib.sha256(f"{seed}:{dataset}:{p['target']['event_id']}:{p['root_side']}".encode()).hexdigest() for p in queue]
        assert hashes==sorted(hashes)
        assert len({p['context_node'] for p in queue})==len(queue)
        assert not {p['context_node'] for p in queue}&contexts
        assert not {p['target']['event_id'] for p in queue}&targets
        assert len(queue)==min(1500,q['available_unused_contexts'])
        _,_,frozen=_load(dataset)
        accepted=[];seen=[];screened=structural=empty=native_checks=profiled=0
        for line in gzip.open(ledger,'rt',encoding='utf-8'):
            record=json.loads(line);index=record['screen_index']
            assert index==screened and record['probe']==queue[index]
            screened+=1;seen.append(record['probe'])
            case=record['intervention_plan']
            if case is None:
                assert record['base_plan'] is None and record['rejection']=='empty_retained_panel'
                empty+=1;continue
            base=record['base_plan']
            assert case['probe']==base['probe']==record['probe'] and case['windows']==base['windows'][0]
            probe=_probe(case['probe']);old=capture_gate(frozen,probe,case['windows'],probe.crossing_outside_time)
            finder=GateClockFinder(frozen.neighbor_finder,probe,case['windows'],probe.crossing_outside_time)
            for s in (0,1):
                node=(probe.target.source,probe.target.destination)[s]
                ns,es,ts=finder.find_before(node,probe.target.timestamp)
                available=[(int(e),int(n),float(np.float32(t))) for n,e,t in zip(ns,es,ts)
                           if int(e) not in set(case['windows'][s])][-20:][::-1]
                assert [(p['id'],p['node'],p['time']) for p in case['pools'][s]]==available
                pool=case['pools'][s]
                ids=finder.get_temporal_neighbor([p['node'] for p in pool],[p['time'] for p in pool],10)[1]
                for rank,(p,history) in enumerate(zip(pool,ids)):
                    assert p['lower_ids']==[int(e) for e in history if e] and p['rank']==rank+1
            found=None;spot=None
            for event in sorted(map(int,case['events'])):
                row=case['events'][str(event)]
                counts,t,c,nt,nc=independent.planned_candidates(case,old,event)
                assert counts==row['baseline']['counts'] and (nt,nc)==(row['structural_treatments'],row['structural_controls'])
                assert row['baseline']['score']==independent.score(counts)
                if not row['treatments']:continue
                profiled+=1;assert found is None
                assert [tuple(d['swaps']) for d in row['treatments']]==t
                assert [tuple(d['swaps']) for d in row['controls']]==c
                for d in row['treatments']+row['controls']:
                    values,expected=independent.assembled(case,event,d['swaps'])
                    np.testing.assert_allclose(values,d['descriptors'],atol=1e-12,rtol=0)
                    assert expected==d['counts']==[counts[s]+d['swaps'][s]['change'] for s in (0,1)]
                    assert sum(expected)==sum(counts) and d['score']==independent.score(expected)
                answer,closest=independent.best(row['treatments'],row['controls'])
                np.testing.assert_allclose(closest[0][0],row['minimum_maximum_relative_error'],atol=1e-12,rtol=0)
                if spot is None:spot=(event,row,closest[1],closest[2])
                if answer is None:assert row['match'] is None
                else:
                    _,i,j,error=answer
                    assert row['match']['treatment_index']==i and row['match']['control_index']==j
                    np.testing.assert_allclose(error,row['match']['relative_errors'],atol=1e-12,rtol=0)
                    found=(event,row,i,j);spot=found
            structural+=int(any(e['structural_treatments'] and e['structural_controls'] for e in case['events'].values()))
            assert (found is not None)==(case['selected'] is not None)
            if found:
                event,row,i,j=found;chosen=case['selected']
                assert chosen['event']==event
                for arm,k in (('treatment',i),('control',j)):
                    assert chosen[arm]['swaps']==row[arm+'s'][k]['swaps']
                    assert chosen[arm]['windows']==independent.real_windows(finder,probe,case['windows'],chosen[arm]['swaps'])
                accepted.append(case)
            assert record['rejection']==(None if found else 'no_fixed_rule_matched_pair')
            # Every enrolled pair gets native descriptors; failed screening cases
            # get arithmetic checks and native spot checks at fixed index multiples25.
            if spot and (found or index%25==0):
                event,row,i,j=spot
                for kind,k in (('treatments',i),('controls',j)):
                    d=row[kind][k];windows=independent.real_windows(finder,probe,case['windows'],d['swaps'])
                    values,counts=independent.native_descriptor(frozen,probe,old,windows,event,row['focal_name'],d['swaps'])
                    np.testing.assert_allclose(values,d['descriptors'],atol=1e-5,rtol=0)
                    assert counts==d['counts'];native_checks+=1
            if len(accepted)==60:
                assert index==source['screened_count']-1
        assert source['cases']==accepted and seen==selection['probes']
        assert screened==source['screened_count'] and structural==source['structural_coverage'] and empty==source['empty_panels']
        assert len(accepted)==60 or screened==len(queue)
        assert selection['enrolled_targets']==[c['probe']['target']['event_id'] for c in accepted]
        assert len(accepted)==locked['datasets'][dataset]['enrolled']
        summary={'screened_queries':screened,'available_unused_contexts':source['available_unused_contexts'],
                 'structurally_eligible_queries':structural,'enrolled_queries':len(accepted),'empty_panels':empty,
                 'minimum_gate':len(accepted)>=30,'native_joint_descriptor_checks':native_checks,'profiled_events':profiled}
        if locked['proceed_to_outcomes']:
            outpath=RESULTS/f'{dataset}_balance_support_outcomes.json';out=load(outpath)
            smoke=load(RESULTS/f'{dataset}_balance_support_smoke2.json')
            assert out['cases'][:2]==smoke['cases']
            assert out['lock_sha256']==smoke['lock_sha256']==sha(RESULTS/'tgat_balance_support_lock.json')
            assert datetime.fromisoformat(out['started_at'])>datetime.fromisoformat(locked['created_at'])
            assert datetime.fromisoformat(smoke['started_at'])>datetime.fromisoformat(locked['created_at'])
            assert len(out['cases'])==len(accepted)
            primary=[];actual_c=[];unified_c=[];loss=[];by_direction={-1:[],1:[]};labels={k:[] for k in ('old','treatment','control')}
            for case,row in zip(accepted,out['cases']):
                sel=case['selected'];event=sel['event']
                assert row['target_event_id']==case['probe']['target']['event_id'] and row['event']==event
                direction=int(np.sign(sel['treatment']['score']-case['events'][str(event)]['baseline']['score']))
                assert row['direction']==direction and direction in (-1,1)
                answers={}
                for name,context in row['contexts'].items():
                    raw=context['physical'];answers[name]=int(independent.qualified(raw));labels[name].append(answers[name])
                    for key,error in context['errors'].items():assert error<=(1e-6 if key=='unmasked' else 1e-5)
                    affine=context['affine'];w=np.array(affine['weights']);d=np.array(affine['deltas'])
                    terms=np.sum(w*d,axis=1)
                    np.testing.assert_allclose(terms,affine['packet_effects'],atol=1e-12,rtol=0)
                    endpoints,C=cancellation(terms,affine['paths'])
                    np.testing.assert_allclose(endpoints,affine['endpoint_effects'],atol=1e-12,rtol=0)
                    np.testing.assert_allclose(C,affine['normalized_cancellation'],atol=1e-12,rtol=0)
                effect=direction*(answers['treatment']-answers['control']);primary.append(effect);by_direction[direction].append(effect)
                common=row['common_readout']
                old=row['contexts']['old']['affine']
                donor=next(j for j,p in enumerate(old['paths']) if p['name']==sel['focal_name'])
                norm=np.linalg.norm(old['weights'][donor])
                assert common['defined']==(norm>1e-12)
                if common['defined']:
                    unit=np.array(old['weights'][donor])/norm
                    np.testing.assert_allclose(unit,common['donor_unit'],atol=1e-12,rtol=0)
                    for name,context in row['contexts'].items():
                        affine=context['affine'];w=np.array(affine['weights']);d=np.array(affine['deltas'])
                        changed=np.linalg.norm(w,axis=1)[:,None]*unit
                        np.testing.assert_allclose(np.linalg.norm(w,axis=1),np.linalg.norm(changed,axis=1),atol=1e-12,rtol=0)
                        endpoints,C=cancellation(np.sum(changed*d,axis=1),affine['paths'])
                        np.testing.assert_allclose(endpoints,common['contexts'][name]['endpoint_effects'],atol=1e-12,rtol=0)
                        np.testing.assert_allclose(C,common['contexts'][name]['normalized_cancellation'],atol=1e-12,rtol=0)
                    actual=direction*(row['contexts']['treatment']['affine']['normalized_cancellation']-row['contexts']['control']['affine']['normalized_cancellation'])
                    uniform=direction*(common['contexts']['treatment']['normalized_cancellation']-common['contexts']['control']['normalized_cancellation'])
                    actual_c.append(actual);unified_c.append(uniform);loss.append(actual-uniform)
            summary.update(primary=mean_ci(primary),primary_counts={str(v):primary.count(v) for v in (-1,0,1)},
                increase=mean_ci(by_direction[1]),decrease=mean_ci(by_direction[-1]),
                qualification_rates={k:float(np.mean(v)) for k,v in labels.items()},
                actual_affine_C_contrast=mean_ci(actual_c),unified_affine_C_contrast=mean_ci(unified_c),readout_dependence=mean_ci(loss),
                outcomes_sha256=sha(outpath),smoke_exact_repeat=True)
            summary['primary_gate']=summary['primary']['mean']>=.05 and summary['primary']['bootstrap_95_interval'][0]>0
            summary['secondary_gate']=len(loss)>=30 and summary['actual_affine_C_contrast']['mean']>0 and summary['readout_dependence']['bootstrap_95_interval'][0]>0
        else:
            assert not list(RESULTS.glob(f'{dataset}_balance_support_*outcomes*.json'))
            assert not (RESULTS/f'{dataset}_balance_support_smoke2.json').exists()
        analysis['datasets'][dataset]=summary
        result['datasets'][dataset]={'screened_ledger_records':screened,'enrolled_queries':len(accepted),'native_joint_descriptor_checks':native_checks}
        print(json.dumps({'audited':dataset,'screened':screened,'enrolled':len(accepted)}),flush=True)
    assert locked['proceed_to_outcomes']==all(d['minimum_gate'] for d in analysis['datasets'].values())
    analysis['primary_result']='NOT_RUN_SUPPORT_INSUFFICIENT' if not locked['proceed_to_outcomes'] else ('PASS' if all(d['primary_gate'] for d in analysis['datasets'].values()) else 'FAIL')
    analysis['secondary_result']='NOT_RUN' if not locked['proceed_to_outcomes'] else ('PASS' if all(d['secondary_gate'] for d in analysis['datasets'].values()) else 'FAIL')
    for name,record in (('tgat_balance_support_analysis.json',analysis),('tgat_balance_support_audit.json',result)):
        p=RESULTS/name;assert not p.exists();p.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(analysis,indent=2));print('Independent support audit PASS')


if __name__=='__main__':main()
