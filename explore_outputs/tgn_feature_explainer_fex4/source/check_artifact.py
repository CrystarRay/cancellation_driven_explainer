"""Verify report links, release fingerprints and independent point estimates."""
import hashlib,json,re
from pathlib import Path
import numpy as np,pandas as pd
root=Path(__file__).resolve().parents[1]
required='REPORT LITERATURE_AND_CODE_AUDIT BASELINE_COMPATIBILITY BENCHMARK_PROTOCOL AGOP_EXPLAINER BASELINE_IMPLEMENTATIONS FEATURE_INTERVENTIONS FAITHFULNESS_RESULTS ATTRIBUTION_ACCURACY STATISTICAL_ANALYSIS COMPUTE_COST FAILURE_ANALYSIS RESEARCH_LOG RECOMMENDATION'.split()
for name in required:
    p=root/(name+'.md');assert p.stat().st_size
    for link in re.findall(r'\]\(([^)\s]+)\)',p.read_text()):
        if link.startswith(('https:','http:','#')):continue
        assert (p.parent/link).exists(),(p,link)
for p,h in json.loads((root/'final_lock.json').read_text())['baselines_locked'].items():assert hashlib.sha256((root.parent/p).read_bytes()).hexdigest()==h
main=pd.read_csv(root/'tables/paired_target_bootstrap.csv')
audit=pd.read_csv(root/'audit/independent_paired.csv').rename(columns={'comparator':'baseline'})
joined=main.merge(audit,on=['candidate','baseline','metric'],suffixes=('_main','_audit'),validate='one_to_one')
assert len(joined)==len(main)==84 and (joined.mean_main-joined.mean_audit).abs().max()<1e-12
q=json.loads((root/'agop/heldout_example_q135462.json').read_text())
y=np.concatenate([r['scores'] for r in q['events']])
with np.load(root/'runs/test/seed11/135462/scores.npz') as data:assert abs(y-data['original_agop_secant']).max()<1e-10
print('All requested reports, linked local evidence, scorer hashes, 84 paired means and fresh example verified.')
