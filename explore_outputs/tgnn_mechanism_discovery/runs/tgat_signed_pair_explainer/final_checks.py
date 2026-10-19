"""Complete candidate bundle, previous evidence, links and job status check."""
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re

RUN=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('candidate',RUN/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
ROOT=e.ROOT;BASE=e.BASE
for slug in ('tgat_cancellation_balance','tgat_balance_intervention','tgat_balance_support',
             'tgat_history_coherence','tgat_training_origin','tgat_training_factors'):
    prior=json.loads((BASE/f'runs/{slug}/run_summary.json').read_text())
    for relative,digest in prior['artifacts_sha256'].items():
        assert e.sha256_file(ROOT/relative)==digest,('Previous evidence changed',relative)
for ds in e.DATASETS:e.read_plan(ds)
manifest=json.loads((RUN/'selections_manifest.json').read_text())
audit=json.loads((RUN/'audit.json').read_text())
analysis=json.loads((RUN/'analysis.json').read_text())
assert audit['status']=='PASS' and audit['lock_sha256']==e.sha256_file(e.LOCK)
assert audit['manifest_sha256']==e.sha256_file(RUN/'selections_manifest.json')
assert audit['analysis_sha256']==e.sha256_file(RUN/'analysis.json')
assert audit['counts']=={'queries':80,'pairs':1200,'fresh_pair_replays':60,'selection_checks':320}
assert analysis['gates']=={'pair_mae':True,'factual':False,'counterfactual':True}
assert analysis['bounded_pilot_better'] is True
for ds in e.DATASETS:
    assert manifest['selections'][ds]==e.sha256_file(RUN/f'{ds}_selections.json')
    assert audit['output_hashes'][ds]['outcomes']==e.sha256_file(RUN/f'{ds}_outcomes.json')
    outcomes=json.loads((RUN/f'{ds}_outcomes.json').read_text())
    assert datetime.fromisoformat(outcomes['started_at'])>datetime.fromisoformat(manifest['created_at'])
assert 'Ran 4 tests' in (RUN/'tests.txt').read_text() and 'OK' in (RUN/'tests.txt').read_text()
jobs=json.loads((RUN/'jobs.json').read_text());accounting=(RUN/'job_accounting.txt').read_text().splitlines()
for name,job in jobs.items():
    row=next(s for s in accounting if s.startswith(job+'|'))
    assert '|COMPLETED|0:0|' in row,row
    if name!='audit':
        assert (RUN/f'{name}_status').read_text().strip()=='SUCCEEDED'
        assert (RUN/f'{name}_exit_code').read_text().strip()=='0'
report=BASE/'TGAT_SIGNED_PAIR_EXPLAINER_REPORT.md'
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
    if not link.startswith('https://'):assert (BASE/link).is_file() or link.endswith('run_summary.json'),link
for ext in ('png','pdf'):assert (BASE/f'TGAT_SIGNED_PAIR_EXPLAINER.{ext}').stat().st_size>1000
assert '## 36.' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
assert report.name in (ROOT/'README.md').read_text()
files=[p for p in sorted(RUN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('run_summary.json','final_checks_output.txt')]
files += [e.PROTOCOL,report,*[BASE/f'TGAT_SIGNED_PAIR_EXPLAINER.{ext}' for ext in ('png','pdf')]]
summary={'status':'complete','candidate_only':True,'model_training_updates':0,
         'datasets':list(e.DATASETS),'targets_per_dataset':40,'pool_size':6,
         'audit':'PASS','counts':audit['counts'],'dedicated_checks':4,'gates':analysis['gates'],
         'bounded_pilot_better':analysis['bounded_pilot_better'],'jobs':jobs,
         'prior_evidence_preserved':True,'scientific_or_resource_deviations':None,
         'artifacts_sha256':{str(p.relative_to(ROOT)):e.sha256_file(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Final checks PASS: candidate and provenance, all5 jobs, 80 queries, 1200 pair outcomes, 60 fresh replays, 4 synthetic tests, six prior evidence bundles')
