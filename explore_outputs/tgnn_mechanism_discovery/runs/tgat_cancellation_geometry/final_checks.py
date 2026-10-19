from pathlib import Path
import hashlib
import json
import re

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_geometry'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def load(p):return json.loads(p.read_text())

analysis=load(RESULTS/'tgat_cancellation_geometry_analysis.json')
audit=load(RESULTS/'tgat_cancellation_geometry_audit.json')
proof=load(RESULTS/'tgat_cancellation_geometry_coefficient_audit.json')
lock=load(RESULTS/'tgat_cancellation_geometry_lock.json')
assert audit['status']==proof['status']=='PASS'
assert audit['script_sha256']==sha(RUN/'audit.py')
assert audit['analysis_sha256']==sha(RESULTS/'tgat_cancellation_geometry_analysis.json')
assert proof['script_sha256']==sha(RUN/'audit_coefficients.py')
assert proof['maximum_coefficient_error']<=1e-5 and proof['maximum_history_delta_error']==0
assert '81 tests passed' in (RUN/'tests.txt').read_text()
assert lock['protocol_sha256']==sha(BASE/'PREREG_TGAT_CANCELLATION_GEOMETRY.md')
checked=0;datafiles=[]
for dataset in ('wikipedia','reddit'):
    for rel,digest in lock['datasets'][dataset]['provenance'].items():
        assert sha(ROOT/rel)==digest,rel;checked+=1
    for split in ('development','replication'):
        assert (RUN/f'{dataset}_{split}/status').read_text().strip()=='SUCCEEDED'
        assert (RUN/f'{dataset}_{split}/exit_code').read_text().strip()=='0'
        p=RESULTS/f'{dataset}_cancellation_geometry_{split}_outcomes.json'
        out=load(p)
        assert sha(p)==audit['datasets'][dataset]['splits'][split]['outcomes_sha256']
        assert out['lock_sha256']==sha(RESULTS/'tgat_cancellation_geometry_lock.json')
        assert sha(ROOT/out['vectors_file'])==out['vectors_sha256']
        datafiles += [p,ROOT/out['vectors_file']]
        smoke=RESULTS/f'{dataset}_cancellation_geometry_{split}_smoke2.json'
        small=load(smoke)
        assert small['cases']==out['cases'][:2]
        assert sha(ROOT/small['vectors_file'])==small['vectors_sha256']
        datafiles += [smoke,ROOT/small['vectors_file']]
        for c in out['cases']:
            for context in ('old','new'):
                for row in c['contexts'][context].values():
                    for donor in row['donors'].values():
                        for arm,cell in donor['cells'].items():
                            assert abs(cell['projection_budget'])<float('inf')
                            if arm=='both_same':assert not cell['qualified'] and not cell['sign_opposition']
        # Primary old context does not silently drop any original eligible or positive.
        s=analysis['datasets'][dataset][split]['old']['focal']
        assert s['undefined_direction_events']==0 and s['undefined_affine_positive_events']==0
        for donor in ('focal','alternate'):
            pair=analysis['datasets'][dataset][split]['old'][donor]['same_history_minus_same_readout_oriented_retention']
            assert pair['bootstrap_95_interval'][0]>0
previous=load(BASE/'runs/tgat_cancellation_nonlinearity/run_summary.json')
for rel,digest in previous['artifacts_sha256'].items():assert sha(ROOT/rel)==digest,rel
report=BASE/'TGAT_CANCELLATION_GEOMETRY_REPORT.md'
text=report.read_text()
for link in re.findall(r'\]\(([^)]+)\)',text):assert (report.parent/link).is_file(),link
for marker in ('58.9%','58.5%','28.5%','36.3%','64.0%','63.3%','32.6%','43.4%'):
    assert marker in text,marker
for suffix in ('png','pdf'):assert (BASE/f'TGAT_CANCELLATION_GEOMETRY.{suffix}').stat().st_size>1000
assert '第28节' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
assert 'TGAT_CANCELLATION_GEOMETRY_REPORT.md' in (ROOT/'README.md').read_text()
accounting=(RUN/'job_accounting.txt').read_text()
for job in (26368,26369,26370,26371):
    line=next(r for r in accounting.splitlines() if r.startswith(f'{job}|'))
    assert '|COMPLETED|0:0|' in line
files=[report,BASE/'TGAT_CANCELLATION_GEOMETRY.png',BASE/'TGAT_CANCELLATION_GEOMETRY.pdf',
    BASE/'PREREG_TGAT_CANCELLATION_GEOMETRY.md',RESULTS/'tgat_cancellation_geometry_lock.json',
    RESULTS/'tgat_cancellation_geometry_analysis.json',RESULTS/'tgat_cancellation_geometry_audit.json',
    RESULTS/'tgat_cancellation_geometry_coefficient_audit.json',*sorted(RUN.glob('*.py')),*sorted(RUN.glob('*.sh')),
    *sorted(RUN.glob('*.txt')),RUN/'jobs.json',*datafiles]
files += [RESULTS/f'{d}_cancellation_geometry_sources.tar.gz' for d in ('wikipedia','reddit')]
summary={'status':'complete','regression_tests':81,'audits':'PASS','jobs':load(RUN/'jobs.json'),
    'declared_source_assets_rechecked':checked,'raw_direction_cells_audited':sum(v['raw_direction_cells_audited'] for d in audit['datasets'].values() for v in d['splits'].values()),
    'packet_vector_pairs_audited':sum(v['packet_vectors_audited'] for d in audit['datasets'].values() for v in d['splits'].values()),
    'independent_coefficients_checked':proof['packet_coefficients_checked'],'replicated_primary_gates':analysis['replicated_primary_gates'],
    'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(f'Final checks PASS: {checked} source/asset declarations;81 tests;{summary["raw_direction_cells_audited"]} direction cells;{summary["packet_vector_pairs_audited"]} vector pairs;all4jobs;old evidence/report links/figures verified.')
