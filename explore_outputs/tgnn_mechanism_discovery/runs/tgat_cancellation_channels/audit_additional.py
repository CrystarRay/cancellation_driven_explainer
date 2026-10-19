from pathlib import Path
import hashlib
import json
import numpy as np

BASE=Path(__file__).resolve().parents[2]
a=json.loads((BASE/'results/tgat_cancellation_channels_analysis.json').read_text())
records=0
for dataset in ('wikipedia','reddit'):
    for split in ('development','replication'):
        out=json.loads((BASE/f'results/{dataset}_cancellation_channels_{split}_outcomes.json').read_text())
        for context in ('old','new'):
            summary=a['datasets'][dataset][split][context]
            for bits in range(1,8):
                values=[r['factorial_ea'][str(bits)] for c in out['cases'] for r in c['contexts'][context].values() if r['eligible']]
                f=summary['factorial_ea_logit_descriptive'][str(bits)]
                expected={'median_signed':float(np.median(values)), 'median_absolute':float(np.median(np.abs(values))),
                          'absolute_p90':float(np.percentile(np.abs(values),90))}
                for key,value in expected.items():assert abs(f[key]-value)<1e-12
                records+=1
assert a['fixed_attention_retention_consistently_higher_than_attention_only']==all(a['datasets'][d][s]['old']['fixed_attention_minus_attention_only_retention']['bootstrap_95_interval'][0]>0 for d in ('wikipedia','reddit') for s in ('development','replication'))
record={'status':'PASS','factorial_summary_groups':records,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(BASE/'results/tgat_cancellation_channels_additional_audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
