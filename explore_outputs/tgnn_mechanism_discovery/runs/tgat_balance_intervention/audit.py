"""Independent feasibility/selection arithmetic and native descriptor spot checks."""
from pathlib import Path
import hashlib
import heapq
import itertools
import json

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_balance_intervention'


def load(path):return json.loads(path.read_text())


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def key(pair):return (pair[0]['rank']+pair[1]['rank'],pair[0]['out'],pair[0]['in'],pair[1]['out'],pair[1]['in'])


def score(counts):return 2*min(counts)/sum(counts) if sum(counts) else 0.


def planned_candidates(case,old,event):
    focal=case['events'][str(event)]['focal_name']
    protected={event,case['probe']['retimed_event_id'],case['probe']['displaced_event_id']}
    groups=[]
    counts=[]
    for s in (0,1):
        groups.append({-1:[],0:[],1:[]})
        counts.append(int(event in case['windows'][s])+sum(
            event in ids for e,ids in zip(old['root_ids'][s],old['lower'][s*2+1]['ids']) if e and e!=event))
        for e,ids in zip(old['root_ids'][s],old['lower'][s*2+1]['ids']):
            e=int(e)
            if not e or e in protected or focal==f'{s}/event:{e}':continue
            for p in case['pools'][s]:
                if p['id'] in protected:continue
                change=int(event in p['lower_ids'])-int(event in ids)
                groups[s][change].append({'side':s,'out':e,'in':p['id'],'rank':p['rank'],'change':change})
    movements=[]
    nt=0
    for d in (-1,1):
        alt=[counts[0]+d,counts[1]-d]
        if min(alt)>=0 and (score(alt)>=.5)!=(score(counts)>=.5) and abs(score(alt)-score(counts))>=.25:
            nt+=len(groups[0][d])*len(groups[1][-d])
            movements.append(itertools.product(groups[0][d],groups[1][-d]))
    t=heapq.nsmallest(32,itertools.chain.from_iterable(movements),key=key)
    nc=len(groups[0][0])*len(groups[1][0])
    c=heapq.nsmallest(32,itertools.product(groups[0][0],groups[1][0]),key=key)
    return counts,t,c,nt,nc


def assembled(case,event,pair):
    parts=[case['side_summaries'][f"{s['side']}/{s['out']}/{s['in']}"] for s in pair]
    rows=[p['events'][str(event)] for p in parts]
    values=[sum(p['focal2'] for p in rows),sum(p['complement2'] for p in rows),
            sum(p['root_gap2'] for p in parts),sum(p['key_gap2'] for p in parts),sum(p['value_gap2'] for p in parts)]
    return np.sqrt(values),[r['count'] for r in rows]


def best(treatments,controls):
    answer=None;closest=None
    for i,t in enumerate(treatments):
        for j,c in enumerate(controls):
            a,b=np.asarray(t['descriptors']),np.asarray(c['descriptors'])
            error=np.abs(a-b)/np.maximum(np.maximum(abs(a),abs(b)),1e-12)
            rank=(float(max(error)),float(sum(error)),key(t['swaps']),key(c['swaps']))
            if closest is None or rank<closest[0]:closest=(rank,i,j)
            if max(error)<=.02 and (answer is None or rank<answer[0]):answer=(rank,i,j,error.tolist())
    return answer,closest


def native_descriptor(frozen,probe,old,windows,event,focal,swaps):
    from sampling_cliff.gate_clock import capture_gate
    from sampling_cliff.path_direction import local_changes
    native=capture_gate(frozen,probe,windows,probe.crossing_outside_time)
    deltas=local_changes(frozen,native,[event])[event]
    p2=c2=root2=key2=value2=0.;counts=[]
    mh=frozen.model.attn_model_list[-1].multi_head_target
    for s in (0,1):
        count=0
        for g in (s*2,s*2+1):
            for r,ids in enumerate(native['lower'][g]['ids']):
                e=0 if g%2==0 else int(native['root_ids'][s,r])
                if event not in ids or (g%2 and e in (0,event)):continue
                count+=1
                name=f'{s}/root' if g%2==0 else f'{s}/event:{e}'
                n2=float((deltas[g][r].double()**2).sum())
                if name==focal:p2+=n2
                else:c2+=n2
        counts.append(count)
        mapping={int(e):j for j,e in enumerate(native['root_ids'][s]) if e}
        switch=swaps[s]
        aligned=[mapping[int(e) if int(e)!=switch['out'] else switch['in']] if e else j
                 for j,e in enumerate(old['root_ids'][s])]
        before,after=old['top'][s],native['top'][s]
        x0=torch.cat([before[n] for n in ('seq','seq_e','seq_t')],-1)
        x1=torch.cat([after[n][:,aligned] for n in ('seq','seq_e','seq_t')],-1)
        gap=(x1-x0).double()
        root2+=float(((after['src']-before['src']).double()**2).sum())
        key2+=float((gap@mh.w_ks.weight.detach().cpu().double().T).square().sum())
        value2+=float((gap@mh.w_vs.weight.detach().cpu().double().T).square().sum())
    return np.sqrt([p2,c2,root2,key2,value2]),counts


def real_windows(finder,probe,old,pair):
    windows=[list(w) for w in old]
    for p in pair:
        s=p['side'];values=set(windows[s])-{0,p['out']}
        assert p['in'] not in values
        values.add(p['in'])
        node=(probe.target.source,probe.target.destination)[s]
        _,ids,_=finder.find_before(node,probe.target.timestamp)
        assert values<=set(ids)
        ordered=[int(e) for e in ids if e in values]
        assert len(ordered)==sum(bool(e) for e in old[s])
        windows[s]=ordered+[0]*(len(old[s])-len(ordered))
    return windows


def mean_ci(values):
    values=np.asarray(values,dtype=float)
    draws=np.random.default_rng(20261015).integers(len(values),size=(10000,len(values)))
    return {'mean':float(values.mean()),'bootstrap_95_interval':np.quantile(values[draws].mean(1),[.025,.975]).tolist(),'query_count':len(values)}


def qualified(raw):
    d0,dp,dc,da=(raw[k] for k in ('d0','dp','dc','da'))
    ep,ec,ea=dp-d0,dc-d0,da-d0
    answer=raw['eligible'] and ep*ec<0 and min(abs(ep),abs(ec))>=.01 and max(abs(ep),abs(ec))-abs(ea)>=.01 and max(abs(dp),abs(dc))-abs(da)>=.01
    assert raw['qualified']==answer
    return bool(answer)


def main():
    from sampling_cliff.history_prediction import _load,_probe
    from sampling_cliff.gate_clock import GateClockFinder,capture_gate
    locked=load(RESULTS/'tgat_balance_intervention_lock.json')
    assert locked['protocol_sha256']==sha(BASE/'PREREG_TGAT_BALANCE_INTERVENTION.md')
    result={'status':'PASS','script_sha256':sha(Path(__file__)),'lock_sha256':sha(RESULTS/'tgat_balance_intervention_lock.json'),'datasets':{}}
    analysis={'proceed_to_outcomes':locked['proceed_to_outcomes'],'datasets':{}}
    for dataset in ('wikipedia','reddit'):
        path=RESULTS/f'{dataset}_balance_intervention_plans.json'
        source=load(path)
        assert sha(path)==locked['datasets'][dataset]['plans_sha256']
        for relative,digest in source['provenance'].items():assert sha(ROOT/relative)==digest,relative
        previous=load(RESULTS/f'{dataset}_cancellation_balance_features.json')['cases']
        assert [c['probe'] for c in source['cases']]==[c['probe'] for c in previous]
        assert len(source['cases'])==100
        _,_,frozen=_load(dataset)
        matched=structural=profiled=0;minima=[];verified=0;cache_rows=0
        for case in source['cases']:
            probe=_probe(case['probe'])
            old=capture_gate(frozen,probe,case['windows'],probe.crossing_outside_time)
            finder=GateClockFinder(frozen.neighbor_finder,probe,case['windows'],probe.crossing_outside_time)
            for s in (0,1):
                node=(probe.target.source,probe.target.destination)[s]
                ns,es,ts=finder.find_before(node,probe.target.timestamp)
                available=[(int(e),int(n),float(np.float32(t))) for n,e,t in zip(ns,es,ts) if int(e) not in set(case['windows'][s])][-20:][::-1]
                assert [(p['id'],p['node'],p['time']) for p in case['pools'][s]]==available
                for rank,p in enumerate(case['pools'][s]):
                    ids=finder.get_temporal_neighbor([p['node']],[p['time']],10)[1][0]
                    assert [int(e) for e in ids if e]==p['lower_ids'] and p['rank']==rank+1
            found=None;case_min=[];spot=None
            for event in sorted(map(int,case['events'])):
                row=case['events'][str(event)]
                counts,t,c,nt,nc=planned_candidates(case,old,event)
                assert counts==row['baseline']['counts']
                assert row['baseline']['score']==score(counts)
                assert (nt,nc)==(row['structural_treatments'],row['structural_controls'])
                if not row['treatments']:continue
                profiled+=1
                assert found is None
                assert [tuple(d['swaps']) for d in row['treatments']]==t
                assert [tuple(d['swaps']) for d in row['controls']]==c
                for d in row['treatments']+row['controls']:
                    values,expected=assembled(case,event,d['swaps'])
                    np.testing.assert_allclose(values,d['descriptors'],atol=1e-12,rtol=0)
                    assert d['counts']==expected and sum(expected)==sum(counts) and d['score']==score(expected)
                    assert expected==[counts[s]+d['swaps'][s]['change'] for s in (0,1)]
                answer,closest=best(row['treatments'],row['controls'])
                assert closest is not None
                np.testing.assert_allclose(closest[0][0],row['minimum_maximum_relative_error'],atol=1e-12,rtol=0)
                case_min.append(closest[0][0])
                if spot is None:spot=(event,row,closest[1],closest[2])
                if answer is None:assert row['match'] is None
                else:
                    _,i,j,error=answer
                    assert row['match']['treatment_index']==i and row['match']['control_index']==j
                    np.testing.assert_allclose(error,row['match']['relative_errors'],atol=1e-12,rtol=0)
                    found=(event,row,i,j);spot=found
            expected_selection=case['selected']
            assert (found is not None)==(expected_selection is not None)
            if found:
                event,row,i,j=found
                assert expected_selection['event']==event
                for arm,index in (('treatment',i),('control',j)):
                    expected=row[arm+'s'][index]
                    assert expected_selection[arm]['swaps']==expected['swaps']
                    assert expected_selection[arm]['windows']==real_windows(finder,probe,case['windows'],expected['swaps'])
                matched+=1
            if any(e['structural_treatments'] and e['structural_controls'] for e in case['events'].values()):structural+=1
            if case_min:minima.append(min(case_min))
            # Native replay of selected pair, or closest pair for the first profiled B
            # in an unmatched query. All other stored candidates get arithmetic checks.
            if spot:
                event,row,i,j=spot
                for kind,index in (('treatments',i),('controls',j)):
                    d=row[kind][index]
                    windows=real_windows(finder,probe,case['windows'],d['swaps'])
                    values,counts=native_descriptor(frozen,probe,old,windows,event,row['focal_name'],d['swaps'])
                    np.testing.assert_allclose(values,d['descriptors'],atol=1e-5,rtol=0)
                    assert counts==d['counts'];verified+=1
            cache_rows+=len(case['side_summaries'])
        assert matched==locked['datasets'][dataset]['matched_queries']
        assert structural==locked['datasets'][dataset]['structurally_eligible_queries']
        summary={'queries':100,'structurally_eligible_queries':structural,'matched_queries':matched,
                 'feasibility_gate':matched>=30,'profiled_event_queries':profiled,'endpoint_snapshots':cache_rows,
                 'queries_with_profiled_candidates':len(minima),
                 'query_best_maximum_discrepancy_quantiles':np.quantile(minima,[0,.25,.5,.75,1]).tolist() if minima else None,
                 'native_joint_descriptor_checks':verified}
        if locked['proceed_to_outcomes']:
            outcomes=load(RESULTS/f'{dataset}_balance_intervention_outcomes.json')
            smoke=load(RESULTS/f'{dataset}_balance_intervention_smoke2.json')
            assert smoke['cases']==outcomes['cases'][:2]
            chosen=[c for c in source['cases'] if c['selected'] is not None]
            values=[];secondary=[]
            for p,y in zip(chosen,outcomes['cases']):
                assert p['probe']['target']['event_id']==y['target_event_id']
                direction=np.sign(p['selected']['treatment']['score']-p['events'][str(y['event'])]['baseline']['score'])
                labels={k:qualified(v['physical']) for k,v in y['contexts'].items()}
                values.append(direction*(int(labels['treatment'])-int(labels['control'])))
                secondary.append(direction*(y['contexts']['treatment']['affine']['normalized_cancellation']-y['contexts']['control']['affine']['normalized_cancellation']))
                for v in y['contexts'].values():
                    for k,error in v['errors'].items():assert error<=(1e-6 if k=='unmasked' else 1e-5)
            summary['primary']=mean_ci(values);summary['affine_endpoint_cancellation_change']=mean_ci(secondary)
            summary['primary_gate']=summary['primary']['mean']>=.05 and summary['primary']['bootstrap_95_interval'][0]>0
        else:
            assert not list(RESULTS.glob(f'{dataset}_balance_intervention_*outcomes*.json'))
            assert not (RESULTS/f'{dataset}_balance_intervention_smoke2.json').exists()
        result['datasets'][dataset]={'native_joint_descriptor_checks':verified,'case_order_count':100,'matched_queries':matched}
        analysis['datasets'][dataset]=summary
    assert locked['proceed_to_outcomes']==all(s['feasibility_gate'] for s in analysis['datasets'].values())
    analysis['primary_result']='NOT_RUN_FEASIBILITY_FAILED' if not locked['proceed_to_outcomes'] else (
        'PASS' if all(s['primary_gate'] for s in analysis['datasets'].values()) else 'FAIL')
    for filename,record in [('tgat_balance_intervention_analysis.json',analysis),('tgat_balance_intervention_audit.json',result)]:
        output=RESULTS/filename
        assert not output.exists()
        output.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(analysis,indent=2))
    print('Independent audit PASS')


if __name__=='__main__':main()
