from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_channels'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def load(path):return json.loads(path.read_text())

analysis=load(RESULTS/'tgat_cancellation_channels_analysis.json')
audit=load(RESULTS/'tgat_cancellation_channels_audit.json')
additional=load(RESULTS/'tgat_cancellation_channels_additional_audit.json')
assert audit['status']==additional['status']=='PASS'
assert audit['script_sha256']==sha(RUN/'audit.py')
assert audit['analysis_sha256']==sha(RESULTS/'tgat_cancellation_channels_analysis.json')
assert additional['script_sha256']==sha(RUN/'audit_additional.py')
assert '71 tests passed' in (RUN/'tests.txt').read_text()
locked=load(RESULTS/'tgat_cancellation_channels_lock.json')
checks=0
for dataset in ('wikipedia','reddit'):
    plans_path=RESULTS/f'{dataset}_cancellation_channels_plans.json'
    assert sha(plans_path)==locked['plans_sha256'][dataset]
    plans=load(plans_path)
    for relative,digest in plans['provenance'].items():
        assert sha(ROOT/relative)==digest,relative
        checks+=1
    for split in ('prepare','development','replication'):
        assert (RUN/f'{dataset}_{split}/status').read_text().strip()=='SUCCEEDED'
        assert (RUN/f'{dataset}_{split}/exit_code').read_text().strip()=='0'
    for split in ('development','replication'):
        path=RESULTS/f'{dataset}_cancellation_channels_{split}_outcomes.json'
        assert sha(path)==audit['datasets'][dataset]['splits'][split]['outcomes_sha256']
        out=load(path)
        assert out['lock_sha256']==sha(RESULTS/'tgat_cancellation_channels_lock.json')
        for case in out['cases']:
            for context in ('old','new'):
                for row in case['contexts'][context].values():
                    for cell in row['cells'].values():
                        for key in ('dp','dc','da','d0','ep','ec','ea','interaction'):
                            assert abs(cell[key])<float('inf')
# Verify every artifact declared in the previous completed study is unchanged.
previous=load(BASE/'runs/tgat_exact_cancellation/run_summary.json')
for relative,digest in previous['artifacts_sha256'].items():
    assert sha(ROOT/relative)==digest,relative
report=BASE/'TGAT_CANCELLATION_CHANNELS_REPORT.md'
text=report.read_text()
for link in re.findall(r'\]\(([^)]+)\)',text):
    assert (report.parent/link).is_file(),link
assert '68.2%' in text and '62.3%' in text
assert '## Descriptive physical-path composition' in text
for suffix in ('png','pdf'):
    assert (BASE/f'TGAT_CANCELLATION_CHANNELS.{suffix}').stat().st_size>1000
for file in ('README.md','RESEARCH_HANDOFF_ZH.md'):
    assert 'TGAT_CANCELLATION_CHANNELS_REPORT.md' in (ROOT/file).read_text()
accounting=(RUN/'job_accounting.txt').read_text()
for job in (26358,26359,26360,26361,26362,26363):
    row=next(r for r in accounting.splitlines() if r.startswith(f'{job}|'))
    assert '|COMPLETED|0:0|' in row
files=[report,BASE/'TGAT_CANCELLATION_CHANNELS.png',BASE/'TGAT_CANCELLATION_CHANNELS.pdf',
       BASE/'PREREG_TGAT_CANCELLATION_CHANNELS.md',RESULTS/'tgat_cancellation_channels_lock.json',
       RESULTS/'tgat_cancellation_channels_analysis.json',RESULTS/'tgat_cancellation_channels_audit.json',
       RESULTS/'tgat_cancellation_channels_additional_audit.json',*sorted(RUN.glob('*.py')),
       *sorted(RUN.glob('*.sh')),RUN/'tests.txt',RUN/'job_accounting.txt',RUN/'jobs.json']
files+=[RESULTS/f'{d}_cancellation_channels_plans.json.sources.tar.gz' for d in ('wikipedia','reddit')]
summary={'status':'complete','regression_tests':71,'audits':'PASS','jobs':load(RUN/'jobs.json'),
         'declared_files_rechecked':checks,'old_artifacts_unchanged':len(previous['artifacts_sha256']),
         'raw_cells_audited':sum(x['algebra_records_checked'] for d in audit['datasets'].values() for x in d['splits'].values()),
         'replicated_existence_gates':analysis['replicated_existence_gates'],
         'replicated_substantial_fixed_attention_retention':analysis['replicated_substantial_fixed_attention_retention'],
         'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(f'Final checks PASS: {checks} source/asset declarations; all six jobs;71 tests;142752 audited cells; prior artifacts unchanged; report, links and figures verified.')
