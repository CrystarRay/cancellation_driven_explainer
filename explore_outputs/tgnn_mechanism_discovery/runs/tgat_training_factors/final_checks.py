from pathlib import Path
import importlib.util
import json
import re

RUN=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('factors',RUN/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
e.verify_lock()
for slug in ('tgat_cancellation_balance','tgat_balance_intervention','tgat_balance_support','tgat_history_coherence','tgat_training_origin'):
    summary=json.loads((e.BASE/f'runs/{slug}/run_summary.json').read_text())
    for relative,digest in summary['artifacts_sha256'].items():
        assert e.sha256_file(e.ROOT/relative)==digest,('Previous evidence changed',relative)
audit=json.loads((RUN/'audit.json').read_text());assert audit['status']=='PASS'
for p,digest in audit['outputs'].items():assert e.sha256_file(e.ROOT/p)==digest
assert e.sha256_file(RUN/'analysis.json')==audit['analysis_sha256']
assert e.sha256_file(e.LOCK)==audit['lock_sha256']
assert audit['counts']=={'factor_cells':3072,'native_cells':1728,'stored_native_logits':8640,'fresh_native_logits':540,'diagonals':576}
assert '92 tests passed' in (RUN/'regression_tests.txt').read_text()
assert 'Ran 6 tests' in (RUN/'tests.txt').read_text() and 'OK' in (RUN/'tests.txt').read_text()
jobs=json.loads((RUN/'jobs.json').read_text());lines=(RUN/'job_accounting.txt').read_text().splitlines()
for name,job in jobs.items():
    row=next(s for s in lines if s.startswith(job+'|'));assert '|COMPLETED|0:0|' in row,row
    batch=next(s for s in lines if s.startswith(job+'.batch|'));rss=batch.split('|')[-1]
    assert rss.endswith('K') and float(rss[:-1])<8*1024**2,rss
    if name!='audit':
        assert (RUN/f'{name}_status').read_text().strip()=='SUCCEEDED'
        assert (RUN/f'{name}_exit_code').read_text().strip()=='0'
smoke=json.loads((RUN/'wikipedia_smoke2.json').read_text())
full=json.loads((RUN/'wikipedia_outcomes.json').read_text())
for seed,rows in smoke['seeds'].items():assert rows==full['seeds'][seed][:2]
report=e.BASE/'TGAT_TRAINING_FACTORS_REPORT.md'
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
    assert (report.parent/link).is_file() or link.endswith('run_summary.json'),link
for ext in ('png','pdf'):assert (e.BASE/f'TGAT_TRAINING_FACTORS.{ext}').stat().st_size>1000
assert '## 35.' in (e.ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
assert report.name in (e.ROOT/'README.md').read_text()
files=[p for p in sorted(RUN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('run_summary.json','final_checks_output.txt')]
files.extend([report,e.PROTOCOL,*[e.BASE/f'TGAT_TRAINING_FACTORS.{ext}' for ext in ('png','pdf')]])
summary={'status':'complete','candidate_only':True,'training_updates':0,'dedicated_checks':6,'regression_checks':92,
         'audit':'PASS','verification_counts':audit['counts'],'jobs':jobs,'prior_evidence_preserved':True,
         'scientific_or_resource_deviations':None,'gates':json.loads((RUN/'analysis.json').read_text())['gates'],
         'artifacts_sha256':{str(p.relative_to(e.ROOT)):e.sha256_file(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Final checks PASS: 98 checks, 3072 factor cells, 1728 nonlinear hybrids, 8640 native logits +540 fresh audit logits; prior five bundles preserved')
