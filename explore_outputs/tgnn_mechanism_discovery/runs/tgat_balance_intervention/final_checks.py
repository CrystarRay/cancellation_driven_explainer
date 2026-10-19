from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_balance_intervention'


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


analysis=json.loads((RESULTS/'tgat_balance_intervention_analysis.json').read_text())
audit=json.loads((RESULTS/'tgat_balance_intervention_audit.json').read_text())
locked=json.loads((RESULTS/'tgat_balance_intervention_lock.json').read_text())
assert audit['status']=='PASS' and audit['script_sha256']==sha(RUN/'audit.py')
assert audit['lock_sha256']==sha(RESULTS/'tgat_balance_intervention_lock.json')
assert '89 tests passed' in (RUN/'tests.txt').read_text()
assert locked['protocol_sha256']==sha(BASE/'PREREG_TGAT_BALANCE_INTERVENTION.md')
jobs=json.loads((RUN/'jobs.json').read_text())
accounting=(RUN/'job_accounting.txt').read_text().splitlines()
for name,job in jobs.items():
    assert (RUN/name/'status').read_text().strip()=='SUCCEEDED'
    assert (RUN/name/'exit_code').read_text().strip()=='0'
    line=next(r for r in accounting if r.startswith(f'{job}|'))
    assert '|COMPLETED|0:0|' in line,line
    rss=next(r for r in accounting if r.startswith(f'{job}.batch|')).split('|')[-1]
    assert rss.endswith('K') and float(rss[:-1])<=6*1024**2
for dataset in ('wikipedia','reddit'):
    source=json.loads((RESULTS/f'{dataset}_balance_intervention_plans.json').read_text())
    assert len(source['cases'])==100
    assert sha(RESULTS/f'{dataset}_balance_intervention_plans.json')==locked['datasets'][dataset]['plans_sha256']
    for relative,digest in source['provenance'].items():assert sha(ROOT/relative)==digest,relative
    assert (RESULTS/f'{dataset}_balance_intervention_plans.json.sources.tar.gz').is_file()
    if not locked['proceed_to_outcomes']:
        assert not list(RESULTS.glob(f'{dataset}_balance_intervention_*outcomes*.json'))
        assert not (RESULTS/f'{dataset}_balance_intervention_smoke2.json').exists()
if not locked['proceed_to_outcomes']:
    assert analysis['primary_result']=='NOT_RUN_FEASIBILITY_FAILED'
    assert set(jobs)=={'wikipedia_prepare','reddit_prepare'}
# Previous completed scientific artifacts are preserved byte for byte.
previous=json.loads((BASE/'runs/tgat_cancellation_balance/run_summary.json').read_text())
for relative,digest in previous['artifacts_sha256'].items():assert sha(ROOT/relative)==digest,relative
report=BASE/'TGAT_BALANCE_INTERVENTION_REPORT.md'
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
    assert (report.parent/link).is_file() or link.endswith('run_summary.json'),link
for suffix in ('png','pdf'):assert (BASE/f'TGAT_BALANCE_INTERVENTION.{suffix}').stat().st_size>1000
assert '## 31. When因果条件：' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
assert 'TGAT_BALANCE_INTERVENTION_REPORT.md' in (ROOT/'README.md').read_text()
files=[p for p in sorted(RUN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='run_summary.json']
files += [*sorted(RESULTS.glob('*_balance_intervention_*.json')),*sorted(RESULTS.glob('*_balance_intervention_*.tar.gz')),
          report,BASE/'PREREG_TGAT_BALANCE_INTERVENTION.md',BASE/'TGAT_BALANCE_INTERVENTION.png',BASE/'TGAT_BALANCE_INTERVENTION.pdf',
          ROOT/'src/sampling_cliff/balance_intervention.py',ROOT/'tests/test_balance_intervention.py']
summary={'status':'complete','regression_tests':89,'independent_audit':'PASS','jobs':jobs,
         'primary_result':analysis['primary_result'],'proceed_to_outcomes':locked['proceed_to_outcomes'],
         'matching_coverage':{d:s['matched_queries'] for d,s in analysis['datasets'].items()},
         'native_joint_descriptor_checks':sum(s['native_joint_descriptor_checks'] for s in analysis['datasets'].values()),
         'prior_balance_artifacts_preserved':len(previous['artifacts_sha256']),
         'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(f"Final checks PASS:89 tests;{len(jobs)} CPU jobs;{summary['native_joint_descriptor_checks']} joint native descriptor replays;prior artifacts intact;{summary['primary_result']}.")
