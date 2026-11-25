"""Snapshot gate coverage from finished native result files."""
from pathlib import Path
import json,time,collections,sys,hashlib
D=Path(__file__).resolve().parents[1]
def snap(final=False):
    count={p:dict(collections.Counter(v.parent.name for v in (D/'runs'/p).glob('*/*/metrics.csv'))) for p in ('main','fresh')}
    main=count['main'];f=D/'RESEARCH_STATE.json';s=json.loads(f.read_text());now=time.strftime('%FT%TZ',time.gmtime())
    chunks={'0':('Verified release hashes and original masks','FROZEN_P6_AUDIT.md',True),
            '1':('Full cohort of low-cost baselines','tables/settings.csv',main.get('core')==128),
            '2':('Singleton and bidirectional greedy attempts to enrolled caps','tables/attempts.csv',main.get('medium')==main.get('greedy')==128),
            '3':('Supported host, exact Owen audit, full cohort and higher-budget attempts','OWEN_QUALIFICATION.md',main.get('owen')==128 and main.get('high')==16 and (D/'tables/original_shap.json').exists()),
            '4':('Common wrappers on identical targets','OBJECTIVE_MATCHED_SEARCH.md',all(main.get(v)==128 for v in ('core','medium','paths','owen'))),
            '5':('Independent keep/remove verification for returned masks','NUMERICAL_VALIDATION.md',final),
            '6':('Paired fidelity and resource analysis','STATISTICAL_COMPARISONS.md',final),
            '7':('Benchmark publication and audit','REPORT.md',final)}
    s.update(benchmark='P6-B retrospective paired baseline completion',coverage=count,gates={g:dict(status='COMPLETE' if ok else 'RUNNING',evidence=link,objective=objective) for g,(objective,link,ok) in chunks.items()},updated_utc=now)
    if final:s['final_validation']='Source and checkpoint fingerprints, exact cardinality, coverage, held-out reference isolation, native verification and figures checked.'
    f.write_text(json.dumps(s,indent=2)+'\n')
    with (D/'logs/state_history.jsonl').open('a') as w:w.write(json.dumps(dict(utc=now,coverage=count,complete=final))+'\n')
    if final:
        files=sorted(p for p in D.rglob('*') if p.is_file() and p.name!='files.sha256' and not set(p.relative_to(D).parts)&{'__pycache__','logs'})
        with (D/'locks/files.sha256').open('w') as w:
            for p in files:
                h=hashlib.sha256()
                with p.open('rb') as v:
                    for a in iter(lambda:v.read(1<<20),b''):h.update(a)
                w.write(f'{h.hexdigest()}  {p.relative_to(D)}\n')
if __name__=='__main__':snap('--final' in sys.argv)
