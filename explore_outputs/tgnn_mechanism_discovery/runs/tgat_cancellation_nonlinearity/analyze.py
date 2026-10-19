from pathlib import Path
import json

import numpy as np

from sampling_cliff.exact_cancellation import rate_record

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/'results'
ARMS={'native':0,'freeze_ln':1,'freeze_merger_relu':2,'freeze_decoder_relu':4,
      'freeze_ln_merger':3,'freeze_ln_decoder':5,'freeze_both_relus':6,'freeze_all':7}

def oriented(native,clamp):
    return bool(clamp['qualified'] and native['ep']*clamp['ep']>0 and native['ec']*clamp['ec']>0)


def summarize(out,context,mode):
    summary={'case_count':len(out['cases']),'arms':{},'context':context,'attention':mode}
    for arm,bits in ARMS.items():
        rates,retention,orientation,full_retention=[],[],[],[]
        qualified,queries,eligible,retained,oriented_count,created=0,0,0,0,0,0
        for case in out['cases']:
            rows=[r for r in case['contexts'][context].values() if r['eligible']]
            positives=[r for r in rows if r['modes'][mode]['cells']['0']['qualified']]
            original=[r for r in rows if r['modes']['dynamic_attention']['cells']['0']['qualified']]
            labels=[r['modes'][mode]['cells'][str(bits)]['qualified'] for r in rows]
            if rows:rates.append(float(np.mean(labels)))
            if positives:
                retention.append(float(np.mean([r['modes'][mode]['cells'][str(bits)]['qualified'] for r in positives])))
                orientation.append(float(np.mean([oriented(r['modes'][mode]['cells']['0'],r['modes'][mode]['cells'][str(bits)]) for r in positives])))
            if original:
                full_retention.append(float(np.mean([oriented(r['modes']['dynamic_attention']['cells']['0'],r['modes'][mode]['cells'][str(bits)]) for r in original])))
            qualified+=sum(labels);queries+=int(any(labels));eligible+=len(rows)
            retained+=sum(r['modes'][mode]['cells'][str(bits)]['qualified'] for r in positives)
            oriented_count+=sum(oriented(r['modes'][mode]['cells']['0'],r['modes'][mode]['cells'][str(bits)]) for r in positives)
            created+=sum(r['modes'][mode]['cells'][str(bits)]['qualified'] and not r['modes'][mode]['cells']['0']['qualified'] for r in rows)
        rr=rate_record(orientation)
        summary['arms'][arm]={'bits':bits,'eligible_events':eligible,'qualified_events':qualified,
            'qualified_queries':queries,'rate':rate_record(rates),'retention':rate_record(retention),
            'oriented_retention':rr,'original_full_oriented_retention_descriptive':rate_record(full_retention),
            'retained_events':retained,'oriented_retained_events':oriented_count,'created_events':created,
            'existence_gate':queries>=10,'substantial_retention_gate':bool(rr['context_count']>=30 and rr['mean'] is not None and rr['mean']>=.50 and rr['bootstrap_95_interval'][0]>.30),
            'substantially_required_gate':bool(rr['mean'] is not None and rr['mean']<=.5 and rr['bootstrap_95_interval'][1]<.7)}
    summary['maximum_errors']={k:max(c['maximum_errors'][k] for c in out['cases']) for k in out['cases'][0]['maximum_errors']}
    summary['nonlinear_interaction_logit_descriptive']={}
    for arm,bits in ARMS.items():
        values=[r['modes'][mode]['cells'][str(bits)]['interaction'] for c in out['cases'] for r in c['contexts'][context].values() if r['eligible']]
        summary['nonlinear_interaction_logit_descriptive'][arm]={'median_absolute':float(np.median(np.abs(values))),
            'absolute_p90':float(np.quantile(np.abs(values),.9)),'maximum_absolute':float(np.max(np.abs(values)))}
    monitors={k:[] for k in ('ln_std_ratio_deviation','merger_gate_flip_fraction','decoder_gate_flip_fraction')}
    cosines=[]
    affine_opposition=[]
    for case in out['cases']:
        for row in case['contexts'][context].values():
            if not row['eligible']:continue
            r=row['modes'][mode]
            for m in r['native_monitors'].values():
                monitors['ln_std_ratio_deviation'] += [abs(x['std_ratio']-1) for x in m['ln']]
                monitors['merger_gate_flip_fraction'] += [x['fraction'] for x in m['merger']]
                monitors['decoder_gate_flip_fraction'].append(m['decoder']['fraction'])
            if r['cells']['7']['qualified'] and r['boundary_cosine'] is not None:
                cosines.append(r['boundary_cosine'])
                affine_opposition.append(r['affine_projected_effects']['p']*r['affine_projected_effects']['c']<0)
    summary['native_monitor_descriptive']={k:{'median':float(np.median(v)),'p90':float(np.quantile(v,.9))} for k,v in monitors.items()}
    summary['affine_positive_geometry_descriptive']={'readouts':len(cosines),'median_boundary_cosine':float(np.median(cosines)) if cosines else None,
        'negative_cosine_readouts':int(sum(v<0 for v in cosines)),'opposed_projection_readouts':int(sum(affine_opposition))}
    return summary


def main():
    result={'datasets':{},'replicated_gates':{},'interpretation':'conditional downstream mechanism; existing case sets'}
    for d in ('wikipedia','reddit'):
        result['datasets'][d]={}
        for s in ('development','replication'):
            out=json.loads((RESULTS/f'{d}_cancellation_nonlinearity_{s}_outcomes.json').read_text())
            smoke=json.loads((RESULTS/f'{d}_cancellation_nonlinearity_{s}_smoke2.json').read_text())
            if smoke['cases']!=out['cases'][:2]:raise RuntimeError('Nonlinearity smoke/full mismatch')
            result['datasets'][d][s]={ctx:{m:summarize(out,ctx,m) for m in ('dynamic_attention','fixed_attention')} for ctx in ('old','new')}
    for mode in ('dynamic_attention','fixed_attention'):
        summaries=[result['datasets'][d][s]['old'][mode] for d in ('wikipedia','reddit') for s in ('development','replication')]
        result['replicated_gates'][mode]={'existence':{arm:all(x['arms'][arm]['existence_gate'] for x in summaries) for arm in ARMS},
            'substantial_all_frozen_oriented_retention':all(x['arms']['freeze_all']['substantial_retention_gate'] for x in summaries),
            'substantially_required':{arm:all(x['arms'][arm]['substantially_required_gate'] for x in summaries) for arm in ('freeze_ln','freeze_merger_relu','freeze_decoder_relu')}}
    (RESULTS/'tgat_cancellation_nonlinearity_analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['replicated_gates'],indent=2))

if __name__=='__main__':main()
