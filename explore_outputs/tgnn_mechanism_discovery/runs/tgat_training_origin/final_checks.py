from pathlib import Path
import hashlib
import json
import re
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery';RESULTS=BASE/'results';RUN=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
for slug in ('tgat_cancellation_balance','tgat_balance_intervention','tgat_balance_support','tgat_history_coherence'):
    prior=load(BASE/f'runs/{slug}/run_summary.json')
    for p,digest in prior['artifacts_sha256'].items():assert sha(ROOT/p)==digest,('Prior evidence changed',p)
locked=load(RESULTS/'tgat_training_origin_lock.json');audit=load(RESULTS/'tgat_training_origin_audit.json');analysis=load(RESULTS/'tgat_training_origin_analysis.json')
assert audit['status']=='PASS' and audit['script_sha256']==sha(RUN/'audit.py')
for p,digest in locked['provenance'].items():assert sha(ROOT/p)==digest,p
assert '92 tests passed' in (RUN/'regression_tests.txt').read_text()
assert '6 training-origin dedicated checks passed' in (RUN/'tests.txt').read_text()
assert (RUN/'locked_sources.tar.gz').is_file()
jobs=load(RUN/'jobs.json');accounting=(RUN/'job_accounting.txt').read_text().splitlines()
for name,job in jobs.items():
    line=next(s for s in accounting if s.startswith(job+'|'));assert '|COMPLETED|0:0|' in line,line
    if name!='benchmark':
        assert (RUN/name/'status').read_text().strip()=='SUCCEEDED' and (RUN/name/'exit_code').read_text().strip()=='0'
    batch=next(s for s in accounting if s.startswith(job+'.batch|'));rss=batch.split('|')[-1]
    assert rss.endswith('K') and float(rss[:-1])<=8*1024**2,rss
cancelled=load(RUN/'cancelled_pending_jobs.json')['jobs'];raw=(RUN/'cancelled_job_accounting.txt').read_text().splitlines()
for job in cancelled:
    matches=[s for s in raw if s.startswith(job+'|')]
    if not matches and job.startswith('26389_') and 1<=int(job.split('_')[1])<=5:
        # Slurm22.05 stores the never-started array tasks in one bitmap row.
        matches=[s for s in raw if s.startswith('26389_[1-5%3]|')]
    assert len(matches)==1,job
    line=matches[0];assert '|CANCELLED' in line,line
    assert '|00:00:00|' in line,line
for ds in ('wikipedia','reddit'):
    plan=load(RESULTS/f'{ds}_training_origin_plan.json');assert len(plan['cases'])==32
    for seed in (101,202,303):
        for arm in ('normal','shuffled'):
            tr=load(RUN/f'{ds}_{seed}_{arm}/trajectory.json');assert tr['cuda_peak_allocated_bytes']<=8*1024**3
            assert tr['hardware'].startswith('NVIDIA H200 MIG')
            for checkpoint in tr['checkpoints'].values():assert sha(ROOT/checkpoint['path'])==checkpoint['sha256']
smoke=load(RESULTS/'wikipedia_training_origin_smoke2.json')
assert smoke['lock_sha256']==sha(RESULTS/'tgat_training_origin_lock.json')
assert smoke['cases']==load(RESULTS/'wikipedia_training_origin_diagnostics.json')['trajectories']['101/normal']['1024']['cases'][:2]
report=BASE/'TGAT_TRAINING_ORIGIN_REPORT.md'
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):assert (report.parent/link).is_file() or link.endswith('run_summary.json'),link
for title in ('TGAT_TRAINING_ORIGIN','TGAT_TRAINING_READOUT_GEOMETRY'):
    for ext in ('png','pdf'):assert (BASE/f'{title}.{ext}').stat().st_size>1000
assert '## 34.' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
assert report.name in (ROOT/'README.md').read_text()
files=[*[p for p in sorted(RUN.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('run_summary.json','final_checks_output.txt')],
       *sorted(RESULTS.glob('*_training_origin_*.json')),report,BASE/'PREREG_TGAT_TRAINING_ORIGIN.md',BASE/'TGAT_TRAINING_ORIGIN.png',BASE/'TGAT_TRAINING_ORIGIN.pdf',BASE/'TGAT_TRAINING_READOUT_GEOMETRY.png',BASE/'TGAT_TRAINING_READOUT_GEOMETRY.pdf']
summary={'status':'complete','dedicated_checks':6,'regression_checks':92,'audit':'PASS','jobs':jobs,'cancelled_unstarted_jobs':cancelled,
         'resource_deviation':'smaller H200 MIG for unstarted seed pairs; same within-pair hardware and frozen scientific design',
         'gates':{k:v for k,v in analysis.items() if k!='datasets'},'checkpoints_audited':audit['checkpoints_audited'],'native_replays':audit['native_replays'],
         'prior_artifacts_preserved':True,'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Final checks PASS:98 checks;6 paired training jobs;2 diagnostic jobs;all checkpoints/locks;prior evidence preserved;reports/figures')
