"""Validate complete evidence bundles and preserve all prior completed evidence."""
from pathlib import Path
import hashlib
import json
import re
ROOT=Path(__file__).resolve().parents[4];BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery';RESULTS=BASE/'results'
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def load(p):return json.loads(p.read_text())
for previous in ('tgat_cancellation_balance','tgat_balance_intervention'):
    summary=load(BASE/f'runs/{previous}/run_summary.json')
    for p,digest in summary['artifacts_sha256'].items():assert sha(ROOT/p)==digest,('prior artifact changed',p)
for slug,title,test_count,section in [('balance_support','BALANCE_SUPPORT',92,32),('history_coherence','HISTORY_COHERENCE',4,33)]:
    run=BASE/f'runs/tgat_{slug}';analysis=load(RESULTS/f'tgat_{slug}_analysis.json');audit=load(RESULTS/f'tgat_{slug}_audit.json')
    audit_source=ROOT/audit['audit_source'] if 'audit_source' in audit else run/'audit.py'
    assert audit['status']=='PASS' and audit['script_sha256']==sha(audit_source)
    assert (f'{test_count} tests passed' if slug=='balance_support' else f'{test_count} dedicated coherence checks passed') in (run/'tests.txt').read_text()
    jobs=load(run/'jobs.json');accounting=(run/'job_accounting.txt').read_text().splitlines()
    for name,job in jobs.items():
        assert (run/name/'status').read_text().strip()=='SUCCEEDED' and (run/name/'exit_code').read_text().strip()=='0'
        line=next(s for s in accounting if s.startswith(f'{job}|'));assert '|COMPLETED|0:0|' in line,line
        batch=next(s for s in accounting if s.startswith(f'{job}.batch|'));rss=batch.split('|')[-1]
        assert rss.endswith('K') and float(rss[:-1])<=6*1024**2,rss
    for dataset in ('wikipedia','reddit'):
        p=RESULTS/f'{dataset}_{slug}_{"plans" if slug=="balance_support" else "features"}.json';source=load(p)
        for relative,digest in source['provenance'].items():assert sha(ROOT/relative)==digest,relative
        assert Path(str(p)+'.sources.tar.gz').is_file()
        assert analysis['datasets'][dataset]['smoke_exact_repeat']
        if slug=='balance_support':
            for case in load(RESULTS/f'{dataset}_balance_support_outcomes.json')['cases']:
                for context in case['contexts'].values():
                    raw=context['physical'];d0,dp,dc,da=[raw[k] for k in ('d0','dp','dc','da')]
                    ep,ec,ea=dp-d0,dc-d0,da-d0
                    for key,value in [('ep',ep),('ec',ec),('ea',ea),('recursive_gain',max(abs(ep),abs(ec))-abs(ea)),('total_gain',max(abs(dp),abs(dc))-abs(da)),('interaction',ea-ep-ec)]:
                        assert abs(raw[key]-value)<=1e-12,(key,raw[key],value)
    report=BASE/f'TGAT_{title}_REPORT.md'
    for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):assert (report.parent/link).is_file() or link.endswith('run_summary.json'),link
    for ext in ('png','pdf'):assert (BASE/f'TGAT_{title}.{ext}').stat().st_size>1000
    assert f'## {section}.' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
    assert report.name in (ROOT/'README.md').read_text()
    files=[*[p for p in sorted(run.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('run_summary.json','final_checks_output.txt')],
           *sorted(RESULTS.glob(f'*_{slug}_*.json')),*sorted(RESULTS.glob(f'*_{slug}_*.tar.gz')),
           report,BASE/f'PREREG_TGAT_{title}.md',BASE/f'TGAT_{title}.png',BASE/f'TGAT_{title}.pdf']
    result={'status':'complete','audit':'PASS','jobs':jobs,'tests':test_count,'analysis':analysis,
            'prior_completed_artifacts_preserved':True,'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
    (run/'run_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Final checks PASS:{slug};{len(jobs)} jobs;all source/input hashes;prior failures preserved;reports/figures')
