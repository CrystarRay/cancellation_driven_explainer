"""Independent recomputation from original vectors and hybrid raw logits."""
from datetime import datetime, timezone
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np

RUN=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('factors',RUN/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)


def attribution(values,n):
    # Independent permutation form rather than runner's subset weights.
    total=np.zeros(n)
    orders=list(itertools.permutations(range(n)))
    for order in orders:
        mask=0
        for j in order:
            after=mask|(1<<j);total[j]+=values[after]-values[mask];mask=after
    return total/len(orders)


def physical(logits):
    d={k:logits['baseline']-logits[k] for k in ('0','p','c','a')}
    ep,ec,ea=[d[k]-d['0'] for k in ('p','c','a')]
    gain=max(abs(ep),abs(ec))-abs(ea);complete=max(abs(d['p']),abs(d['c']))-abs(d['a'])
    qualified=bool(ep*ec<0 and min(abs(ep),abs(ec))>=.01 and gain>=.01 and complete>=.01)
    budget=abs(ep)+abs(ec)
    return {'d0':d['0'],'dp':d['p'],'dc':d['c'],'da':d['a'],'ep':ep,'ec':ec,'ea':ea,
            'recursive_gain':gain,'total_gain':complete,'interaction':ea-ep-ec,
            'qualified':qualified},(budget-abs(ea))/budget if budget>1e-12 else 0.


def main():
    e.verify_lock();e.origin.setup(20261015)
    analysis=json.loads((RUN/'analysis.json').read_text())
    totals={'factor_cells':0,'native_cells':0,'stored_native_logits':0,'fresh_native_logits':0,'diagonals':0}
    output_hashes={};max_native=0.;max_fresh=0.
    for ds in ('wikipedia','reddit'):
        path=RUN/f'{ds}_outcomes.json';out=json.loads(path.read_text());output_hashes[str(path.relative_to(e.ROOT))]=e.sha256_file(path)
        old=json.loads((e.BASE/f'results/{ds}_training_origin_diagnostics.json').read_text())
        plan=e.origin.read_plan(ds)
        _,data,ngh,cls=e.origin.data_for(ds);finder=e.build_neighbor_finder(data.events,ngh)
        assert out['lock_sha256']==e.sha256_file(e.LOCK)
        for seed in e.SEEDS:
            rows=out['seeds'][str(seed)];assert len(rows)==32
            original=e.old_rows(old,seed)
            factor_aggregates={ref:{metric:[] for metric in ('C','strong')} for ref in ('I','S')}
            coverage={ref:0 for ref in ('I','S')}
            for index,(row,case) in enumerate(zip(rows,plan['cases'])):
                assert row['target_event_id']==case['probe']['target']['event_id'] and row['event']==case['event']
                for ref in ('I','S'):
                    sources=[original[s][index]['measurement']['affine'] for s in (ref,'N')]
                    assert e.identity(sources[0]['paths'])==e.identity(sources[1]['paths'])
                    focal=[p['name'] for p in sources[0]['paths']].index(case['focal_name'])
                    w=np.array([s['weights'] for s in sources]);d=np.array([s['deltas'] for s in sources])
                    norms=np.sqrt(np.sum(w*w,axis=2));defined=bool(np.all(norms>1e-12))
                    r=row['factors'][ref];assert r['defined']==defined
                    if not defined:continue
                    coverage[ref]+=1;values={m:{} for m in ('C','strong')}
                    for bits in range(8):
                        u=bits%2;n=(bits//2)%2;h=bits//4
                        terms=np.sum((w[u]/norms[u,:,None])*norms[n,:,None]*d[h],axis=1)
                        ep=terms[focal];ec=sum(terms[j] for j in range(len(terms)) if j!=focal);budget=abs(ep)+abs(ec)
                        expected={'ep':ep,'ec':ec,'ea':ep+ec,'budget':budget,
                                  'C':(budget-abs(ep+ec))/budget if budget>1e-12 else 0.,
                                  'strong':bool(ep*ec<0 and min(abs(ep),abs(ec))>=.01 and max(abs(ep),abs(ec))-abs(ep+ec)>=.01)}
                        actual=r['cells'][str(bits)]
                        assert np.max(abs(terms-np.array(actual['terms'])))<1e-10
                        for k,v in expected.items():
                            assert actual[k]==v if isinstance(v,bool) else abs(actual[k]-v)<1e-10
                        assert abs(actual['unit_matrix_C']-expected['C'])<1e-10
                        for m in values:values[m][bits]=float(expected[m])
                        totals['factor_cells']+=1
                    for m,v in values.items():
                        shares=attribution(v,3)
                        assert np.max(abs(shares-np.array(r['shapley'][m])))<1e-10
                        assert np.max(abs(np.array([v[7]-v[7^(1<<j)] for j in range(3)])-r['final_minus_revert'][m]))<1e-10
                        factor_aggregates[ref][m].append(shares)
                for key,cell in row['hybrids'].items():
                    expected,c=physical(cell['logits'])
                    for k,v in expected.items():
                        assert cell['physical'][k]==v if isinstance(v,bool) else abs(cell['physical'][k]-v)<1e-10
                    assert abs(cell['C_native']-c)<1e-10
                    error=max(abs(cell['logits'][k]-cell['native_logits'][k]) for k in cell['logits'])
                    assert error<=1e-5;max_native=max(max_native,error)
                    totals['native_cells']+=1;totals['stored_native_logits']+=5
                    donor,receiver=key.split('/')
                    if donor==receiver:
                        prior=original[donor][index]['measurement']['physical']
                        assert expected['qualified']==prior['qualified']
                        assert max(abs(expected[k]-prior[k]) for k in expected if k!='qualified')<1e-5
                        assert cell['diagonal_errors']['unmasked']<=1e-6
                        assert cell['diagonal_errors']['vectors']<=1e-5
                        totals['diagonals']+=1
            for ref in ('I','S'):
                summary=analysis['datasets'][ds][ref]['seeds'][str(seed)]
                assert summary['coverage']==coverage[ref]
                for m,v in factor_aggregates[ref].items():
                    assert np.max(abs(np.mean(v,axis=0)-summary['factor_shapley'][m]))<1e-10
                for m in ('qualified','C_native'):
                    values={}
                    for bits in range(4):
                        donor='N' if bits&1 else ref;receiver='N' if bits&2 else ref
                        cells=[r['hybrids'][f'{donor}/{receiver}'] for r in rows]
                        values[bits]=float(np.mean([c['physical']['qualified'] if m=='qualified' else c[m] for c in cells]))
                    assert np.max(abs(attribution(values,2)-summary['native_shapley'][m]))<1e-10
            # Fresh native inference of first2 preselected queries in every cell.
            models=e.models_for(ds,seed,data,finder,cls)
            for index,case in enumerate(plan['cases'][:2]):
                donors={s:e.bundle(models[s],case) for s in e.STATES}
                for donor,receiver in itertools.product(e.STATES,repeat=2):
                    stored=rows[index]['hybrids'][f'{donor}/{receiver}']
                    for name,values in donors[donor]['inputs'].items():
                        native=e.channels.native_score(models[receiver],e._probe(case['probe']),case['windows'],donors[donor]['baseline'],
                                                       None if name=='baseline' else case['event'],values,None,7)
                        error=abs(native-stored['logits'][name]);assert error<=1e-5;max_fresh=max(max_fresh,error)
                        totals['fresh_native_logits']+=1
            del models
            print(f'Audited {ds} seed{seed}: all factor/hybrid arithmetic and fresh native replays',flush=True)
    # Gates independently checked against their declared scalar criteria.
    for kind in ('factors','native_modules'):
        for name,root in analysis['gates'][kind].items():
            groups=[root] if kind=='factors' else list(root.values())
            for group in groups:
                for ref,comparison in group['contrasts'].items():
                    for ds,check in comparison['datasets'].items():
                        v=check['values'];coverage=all(s['coverage']>=24 for s in analysis['datasets'][ds][ref]['seeds'].values())
                        seeds=list(analysis['datasets'][ds][ref]['seeds'].values())
                        if kind=='factors':
                            j,metric={'direction':(0,'C'),'magnitude':(1,'strong'),'history':(2,'C')}[name]
                            reconstructed=[s['factor_shapley'][metric][j] for s in seeds]
                        else:
                            j=0 if name=='interface' else 1
                            metric=next(k for k,g in root.items() if g is group)
                            reconstructed=[s['native_shapley'][metric][j] for s in seeds]
                        assert np.max(abs(np.array(v)-reconstructed))<1e-10
                        assert abs(check['mean']-sum(v)/len(v))<1e-10
                        expected=min(v)>0 and sum(v)/len(v)>=.05 and (coverage or kind!='factors')
                        assert check['pass']==expected
                    assert comparison['pass']==all(c['pass'] for c in comparison['datasets'].values())
                assert group['pass']==all(c['pass'] for c in group['contrasts'].values())
    result={'status':'PASS','finished_at':datetime.now(timezone.utc).isoformat(),'counts':totals,
            'max_stored_native_error':max_native,'max_fresh_native_error':max_fresh,'outputs':output_hashes,
            'analysis_sha256':e.sha256_file(RUN/'analysis.json'),'lock_sha256':e.sha256_file(e.LOCK)}
    e.save(RUN/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
