from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / 'explore_outputs/tgnn_mechanism_discovery'
RESULTS = BASE / 'results'
RUN = BASE / 'runs/tgat_cancellation_balance'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


analysis = json.loads((RESULTS / 'tgat_cancellation_balance_analysis.json').read_text())
audit = json.loads((RESULTS / 'tgat_cancellation_balance_audit.json').read_text())
assert audit['status'] == 'PASS'
assert audit['script_sha256'] == sha(RUN / 'audit.py')
assert audit['analysis_sha256'] == sha(RESULTS / 'tgat_cancellation_balance_analysis.json')
assert '84 tests passed' in (RUN / 'tests.txt').read_text()
jobs = json.loads((RUN / 'jobs.json').read_text())
assert set(jobs) == {'wikipedia_prepare', 'reddit_prepare', 'wikipedia_evaluate', 'reddit_evaluate'}
accounting = (RUN / 'job_accounting.txt').read_text().splitlines()
for name, job in jobs.items():
    assert (RUN / name / 'status').read_text().strip() == 'SUCCEEDED'
    assert (RUN / name / 'exit_code').read_text().strip() == '0'
    line = next(line for line in accounting if line.startswith(f'{job}|'))
    assert '|COMPLETED|0:0|' in line, line
    batch = next(line for line in accounting if line.startswith(f'{job}.batch|'))
    rss = batch.split('|')[-1]
    if rss.endswith('K'):
        assert float(rss[:-1]) <= 6 * 1024 ** 2
    else:
        raise AssertionError(f'Unexpected MaxRSS unit: {rss}')
for dataset in ('wikipedia', 'reddit'):
    features = json.loads((RESULTS / f'{dataset}_cancellation_balance_features.json').read_text())
    for relative, digest in features['provenance'].items():
        assert sha(ROOT / relative) == digest, relative
    assert (RESULTS / f'{dataset}_cancellation_balance_features.json.sources.tar.gz').is_file()
    assert analysis['datasets'][dataset]['smoke_exact_repeat']
report = BASE / 'TGAT_CANCELLATION_BALANCE_REPORT.md'
for link in re.findall(r'\]\(([^)]+)\)', report.read_text()):
    assert (report.parent / link).is_file() or link.endswith('run_summary.json'), link
for suffix in ('png', 'pdf'):
    assert (BASE / f'TGAT_CANCELLATION_BALANCE.{suffix}').stat().st_size > 1000
assert '## 30. When：' in (ROOT / 'RESEARCH_HANDOFF_ZH.md').read_text()
assert 'TGAT_CANCELLATION_BALANCE_REPORT.md' in (ROOT / 'README.md').read_text()
files = [*[p for p in sorted(RUN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts],
         *sorted(RESULTS.glob('*_cancellation_balance_*.json')),
         *sorted(RESULTS.glob('*_cancellation_balance_*.tar.gz')),
         report, BASE / 'PREREG_TGAT_CANCELLATION_BALANCE.md',
         BASE / 'TGAT_CANCELLATION_BALANCE.png', BASE / 'TGAT_CANCELLATION_BALANCE.pdf',
         ROOT / 'src/sampling_cliff/cancellation_balance.py', ROOT / 'tests/test_cancellation_balance.py']
files = [p for p in files if p.name != 'run_summary.json']
summary = {'status': 'complete', 'regression_tests': 84, 'audit': 'PASS', 'jobs': jobs,
           'replicated_condition': analysis['replicated_condition'],
           'native_memberships_checked': sum(d['native_memberships_checked'] for d in audit['datasets'].values()),
           'artifacts_sha256': {str(p.relative_to(ROOT)): sha(p) for p in files}}
(RUN / 'run_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f"Final checks PASS:84 tests;4 jobs;{summary['native_memberships_checked']} native memberships;locked sources;reports/figures.")
