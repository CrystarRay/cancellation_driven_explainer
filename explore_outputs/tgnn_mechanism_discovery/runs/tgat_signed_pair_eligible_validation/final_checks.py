"""Verify frozen inputs, prospective ordering, independent audit and old bundles."""
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re

RUN=Path(__file__).resolve().parent
ROOT=RUN.parents[3]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
PILOT=RUN.parent/'tgat_signed_pair_explainer'
spec=importlib.util.spec_from_file_location('locked_pilot',PILOT/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
e.RUN=RUN;e.LOCK=RUN/'lock.json'

for slug in ('tgat_cancellation_balance','tgat_balance_intervention','tgat_balance_support',
             'tgat_history_coherence','tgat_training_origin','tgat_training_factors',
             'tgat_signed_pair_explainer'):
    previous=json.loads((BASE/f'runs/{slug}/run_summary.json').read_text())
    for relative,digest in previous['artifacts_sha256'].items():
        assert e.sha256_file(ROOT/relative)==digest,('Previous evidence changed',relative)

lock=json.loads(e.LOCK.read_text())
for ds in e.DATASETS:e.read_plan(ds)
assert lock['pilot_lock_sha256']==e.sha256_file(PILOT/'lock.json')
manifest=json.loads((RUN/'selections_manifest.json').read_text())
analysis=json.loads((RUN/'analysis.json').read_text())
audit=json.loads((RUN/'audit.json').read_text())
assert manifest['lock_sha256']==e.sha256_file(e.LOCK)
assert audit['status']=='PASS' and audit['lock_sha256']==e.sha256_file(e.LOCK)
assert audit['manifest_sha256']==e.sha256_file(RUN/'selections_manifest.json')
assert audit['analysis_sha256']==e.sha256_file(RUN/'analysis.json')
assert audit['counts']=={'queries':119,'pairs':1785,'fresh_pair_replays':60,
                         'selection_checks':476}
assert analysis['gates']=={'pair_mae':True,'factual':False,'counterfactual':True}
assert analysis['bounded_pilot_better'] is True
assert 'Traceback' in (RUN.parent/'tgat_signed_pair_validation/prepare_output.txt').read_text()
assert not (RUN.parent/'tgat_signed_pair_validation/selections_manifest.json').exists()
for ds,expected in (('wikipedia',59),('reddit',60)):
    plan=e.read_plan(ds)
    assert len(plan['cases'])==expected and plan['remaining_denominator']==60
    assert len(plan['ineligible_target_ids'])==60-expected
    assert len({x['target']['event_id'] for x in plan['cases']})==expected
    assert not {x['target']['event_id'] for x in plan['cases']}&set(plan['pilot_excluded_target_ids'])
    assert manifest['selections'][ds]==e.sha256_file(RUN/f'{ds}_selections.json')
    assert audit['output_hashes'][ds]['outcomes']==e.sha256_file(RUN/f'{ds}_outcomes.json')
    selections=json.loads((RUN/f'{ds}_selections.json').read_text())
    outcome=json.loads((RUN/f'{ds}_outcomes.json').read_text())
    assert len(selections['cases'])==len(outcome['cases'])==expected
    assert datetime.fromisoformat(outcome['started_at'])>datetime.fromisoformat(manifest['created_at'])
assert json.loads((RUN/'wikipedia_plan.json').read_text())['ineligible_target_ids']==[17069]

jobs=json.loads((RUN/'jobs.json').read_text())
accounting=(RUN/'job_accounting.txt').read_text().splitlines()
for name,job in jobs.items():
    assert any(s.startswith(job+'|COMPLETED|0:0|') for s in accounting),(name,job)
    assert (RUN/f'{name}_status').read_text().strip()=='SUCCEEDED'
    assert (RUN/f'{name}_exit_code').read_text().strip()=='0'

report=BASE/'TGAT_SIGNED_PAIR_VALIDATION_REPORT.md'
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
    if not link.startswith('https://'):
        assert (BASE/link).is_file() or link.endswith('run_summary.json'),link
assert '## 37.' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
assert report.name in (ROOT/'README.md').read_text()

files=[p for p in sorted(RUN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
       and p.name not in ('run_summary.json','final_checks_output.txt')]
files += [BASE/'PREREG_TGAT_SIGNED_PAIR_ELIGIBLE_VALIDATION.md',report]
summary={'status':'complete','candidate_only':True,'model_training_updates':0,
         'datasets':list(e.DATASETS),'remaining_denominator_per_dataset':60,
         'eligible_counts':{'wikipedia':59,'reddit':60},
         'ineligible_target_ids':{'wikipedia':[17069],'reddit':[]},
         'pool_size':6,'audit':'PASS','counts':audit['counts'],
         'gates':analysis['gates'],'bounded_eligible_validation_better':analysis['bounded_pilot_better'],
         'jobs':jobs,'all60_protocol_status':'input_feasibility_failed',
         'prior_evidence_preserved':True,'scientific_or_resource_deviations':None,
         'artifacts_sha256':{str(p.relative_to(ROOT)):e.sha256_file(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Final checks PASS: 119 eligible queries, 1785 pair outcomes, 60 fresh replays, 7 prior bundles, all 4 jobs')
