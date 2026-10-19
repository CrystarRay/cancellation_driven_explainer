from pathlib import Path
import json

import numpy as np

from sampling_cliff.exact_cancellation import rate_record

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/'results'
ARMS=('actual','same_history_direction','same_readout_direction','both_same')

def oriented(a,b):return bool(b['qualified'] and a['ep']*b['ep']>0 and a['ec']*b['ec']>0)


def summarize(out,context,donor):
    summary={'case_count':len(out['cases']),'arms':{},'donor':donor,'context':context}
    all_rows=[r for c in out['cases'] for r in c['contexts'][context].values() if r['physical_eligible']]
    undefined=[r for r in all_rows if not r['donors'][donor]['defined']]
    summary['physical_eligible_events']=len(all_rows)
    summary['undefined_direction_events']=len(undefined)
    summary['undefined_affine_positive_events']=sum(r['actual']['qualified'] for r in undefined)
    for arm in ARMS:
        stats={k:[] for k in ('rate','qualified_retention','oriented_retention','sign_opposition_retention',
            'meaningful_opposition_retention','normalized_cancellation_change','projection_budget_ratio')}
        total,queries,defined,positive,retained,orient,created,opposed_but_unqualified=0,0,0,0,0,0,0,0
        c_values=[];budgets=[]
        for case in out['cases']:
            rows=[r for r in case['contexts'][context].values() if r['physical_eligible'] and r['donors'][donor]['defined']]
            positives=[r for r in rows if r['actual']['qualified']]
            cells=[r['donors'][donor]['cells'][arm] for r in rows]
            flags=[c['qualified'] for c in cells]
            if rows:stats['rate'].append(float(np.mean(flags)))
            if positives:
                actual=[r['actual'] for r in positives]
                changed=[r['donors'][donor]['cells'][arm] for r in positives]
                stats['qualified_retention'].append(float(np.mean([c['qualified'] for c in changed])))
                stats['oriented_retention'].append(float(np.mean([oriented(a,c) for a,c in zip(actual,changed)])))
                stats['sign_opposition_retention'].append(float(np.mean([c['sign_opposition'] for c in changed])))
                stats['meaningful_opposition_retention'].append(float(np.mean([c['opposed_meaningful'] for c in changed])))
                stats['normalized_cancellation_change'].append(float(np.mean([c['normalized_cancellation']-a['normalized_cancellation'] for a,c in zip(actual,changed)])))
                stats['projection_budget_ratio'].append(float(np.mean([c['projection_budget']/a['projection_budget'] for a,c in zip(actual,changed)])))
                c_values += [c['normalized_cancellation'] for c in changed]
                budgets += [c['projection_budget']/a['projection_budget'] for a,c in zip(actual,changed)]
                positive+=len(positives)
                retained+=sum(c['qualified'] for c in changed)
                orient+=sum(oriented(a,c) for a,c in zip(actual,changed))
                opposed_but_unqualified+=sum(c['sign_opposition'] and not c['qualified'] for c in changed)
            total+=sum(flags);queries+=int(any(flags));defined+=len(rows)
            created+=sum(c['qualified'] and not r['actual']['qualified'] for r,c in zip(rows,cells))
        records={k:rate_record(v) for k,v in stats.items()}
        ori=records['oriented_retention'];opp=records['sign_opposition_retention']
        summary['arms'][arm]={'qualified_events':total,'qualified_queries':queries,'defined_eligible_events':defined,
            'affine_positive_events':positive,'retained_positive_events':retained,'oriented_retained_events':orient,
            'created_events':created,'opposed_but_unqualified_positive_events':opposed_but_unqualified,
            **records,'projection_budget_ratio_readout_median':float(np.median(budgets)) if budgets else None,
            'normalized_cancellation_readout_median':float(np.median(c_values)) if c_values else None,
            'existence_gate':queries>=10,'strong_persistence_gate':bool(ori['context_count']>=30 and ori['mean'] is not None and ori['mean']>=.5 and ori['bootstrap_95_interval'][0]>.3),
            'direction_dependence_gate':bool(opp['mean'] is not None and opp['mean']<=.5 and opp['bootstrap_95_interval'][1]<.7)}
    paired=[]
    for c in out['cases']:
        rows=[r for r in c['contexts'][context].values() if r['physical_eligible'] and r['donors'][donor]['defined'] and r['actual']['qualified']]
        if rows:paired.append(float(np.mean([int(oriented(r['actual'],r['donors'][donor]['cells']['same_history_direction']))-int(oriented(r['actual'],r['donors'][donor]['cells']['same_readout_direction'])) for r in rows])))
    summary['same_history_minus_same_readout_oriented_retention']=rate_record(paired)
    summary['maximum_errors']={k:max(c['maximum_errors'][k] for c in out['cases']) for k in out['cases'][0]['maximum_errors']}
    return summary


def main():
    result={'datasets':{},'replicated_primary_gates':{},'scope':'existing cohorts;conditional fixed-attention+LMD affine model'}
    for dataset in ('wikipedia','reddit'):
        result['datasets'][dataset]={}
        for split in ('development','replication'):
            out=json.loads((RESULTS/f'{dataset}_cancellation_geometry_{split}_outcomes.json').read_text())
            smoke=json.loads((RESULTS/f'{dataset}_cancellation_geometry_{split}_smoke2.json').read_text())
            if smoke['cases']!=out['cases'][:2]:raise RuntimeError('Geometry smoke/full mismatch')
            result['datasets'][dataset][split]={ctx:{donor:summarize(out,ctx,donor) for donor in ('focal','alternate')} for ctx in ('old','new')}
    summaries=[result['datasets'][d][s]['old']['focal'] for d in ('wikipedia','reddit') for s in ('development','replication')]
    g=result['replicated_primary_gates']
    g['heterogeneous_readouts_alone_exist']=all(s['arms']['same_history_direction']['existence_gate'] for s in summaries)
    g['heterogeneous_histories_alone_exist']=all(s['arms']['same_readout_direction']['existence_gate'] for s in summaries)
    g['strong_readout_only_persistence']=all(s['arms']['same_history_direction']['strong_persistence_gate'] for s in summaries)
    g['strong_history_only_persistence']=all(s['arms']['same_readout_direction']['strong_persistence_gate'] for s in summaries)
    g['history_direction_dependence_under_focal_intervention']=all(s['arms']['same_history_direction']['direction_dependence_gate'] for s in summaries)
    g['readout_direction_dependence_under_focal_intervention']=all(s['arms']['same_readout_direction']['direction_dependence_gate'] for s in summaries)
    g['both_uniform_algebraic_sanity']=all(s['arms']['both_same']['qualified_events']==0 for s in summaries)
    path=RESULTS/'tgat_cancellation_geometry_analysis.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(g,indent=2))

if __name__=='__main__':main()
