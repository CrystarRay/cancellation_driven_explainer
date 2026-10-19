from pathlib import Path
import hashlib
import json
import re

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_nonlinearity'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def load(path):return json.loads(path.read_text())

analysis=load(RESULTS/'tgat_cancellation_nonlinearity_analysis.json')
audit=load(RESULTS/'tgat_cancellation_nonlinearity_audit.json')
proof=load(RESULTS/'tgat_cancellation_nonlinearity_affine_audit.json')
lock=load(RESULTS/'tgat_cancellation_nonlinearity_lock.json')
assert audit['status']==proof['status']=='PASS'
assert audit['script_sha256']==sha(RUN/'audit.py')
assert audit['analysis_sha256']==sha(RESULTS/'tgat_cancellation_nonlinearity_analysis.json')
assert proof['script_sha256']==sha(RUN/'audit_affine.py')
assert proof['maximum_projection_error']<=1e-5
assert sha(BASE/'PREREG_TGAT_CANCELLATION_NONLINEARITY.md')==lock['protocol_sha256']
assert '75 tests passed' in (RUN/'tests.txt').read_text()
assert 'torch' in (RUN/'tests_prelock_failure.txt').read_text()
files_checked=0
monitor_groups=0
for dataset in ('wikipedia','reddit'):
    for relative,digest in lock['datasets'][dataset]['provenance'].items():
        assert sha(ROOT/relative)==digest,relative
        files_checked+=1
    for split in ('development','replication'):
        assert (RUN/f'{dataset}_{split}/status').read_text().strip()=='SUCCEEDED'
        assert (RUN/f'{dataset}_{split}/exit_code').read_text().strip()=='0'
        p=RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_outcomes.json'
        assert sha(p)==audit['datasets'][dataset]['splits'][split]['outcomes_sha256']
        out=load(p)
        assert out['lock_sha256']==sha(RESULTS/'tgat_cancellation_nonlinearity_lock.json')
        for context in ('old','new'):
            for c in out['cases']:
                for row in c['contexts'][context].values():
                    direct=[cell['d0'] for m in row['modes'].values() for cell in m['cells'].values()]
                    assert len(set(direct))==1
            for mode in ('dynamic_attention','fixed_attention'):
                groups={'ln_std_ratio_deviation':[],'merger_gate_flip_fraction':[],'decoder_gate_flip_fraction':[]}
                cosines=[];opposed=[]
                for c in out['cases']:
                    for row in c['contexts'][context].values():
                        if not row['eligible']:continue
                        r=row['modes'][mode]
                        for monitor in r['native_monitors'].values():
                            groups['ln_std_ratio_deviation'] += [abs(v['std_ratio']-1) for v in monitor['ln']]
                            groups['merger_gate_flip_fraction'] += [v['fraction'] for v in monitor['merger']]
                            groups['decoder_gate_flip_fraction'].append(monitor['decoder']['fraction'])
                        if r['cells']['7']['qualified'] and r['boundary_cosine'] is not None:
                            cosines.append(r['boundary_cosine'])
                            opposed.append(r['affine_projected_effects']['p']*r['affine_projected_effects']['c']<0)
                summary=analysis['datasets'][dataset][split][context][mode]
                for key,values in groups.items():
                    expected={'median':float(np.median(values)),'p90':float(np.percentile(values,90))}
                    for k,v in expected.items():assert abs(v-summary['native_monitor_descriptive'][key][k])<1e-12
                    monitor_groups+=1
                geometry=summary['affine_positive_geometry_descriptive']
                assert geometry['readouts']==len(cosines)
                assert geometry['negative_cosine_readouts']==sum(x<0 for x in cosines)
                assert geometry['opposed_projection_readouts']==sum(opposed)
                if cosines:assert geometry['median_boundary_cosine']==float(np.median(cosines))
previous=load(BASE/'runs/tgat_cancellation_channels/run_summary.json')
for relative,digest in previous['artifacts_sha256'].items():assert sha(ROOT/relative)==digest,relative
report=BASE/'TGAT_CANCELLATION_NONLINEARITY_REPORT.md'
text=report.read_text()
for link in re.findall(r'\]\(([^)]+)\)',text):assert (report.parent/link).is_file(),link
for marker in ('82.0%','81.4%','66.6%','58.2%','85.6%','85.5%','need NOT'):
    assert marker in text,marker
for suffix in ('png','pdf'):assert (BASE/f'TGAT_CANCELLATION_NONLINEARITY.{suffix}').stat().st_size>1000
assert '第27节' in (ROOT/'RESEARCH_HANDOFF_ZH.md').read_text()
accounting=(RUN/'job_accounting.txt').read_text()
for job in (26364,26365,26366,26367):
    record=next(r for r in accounting.splitlines() if r.startswith(f'{job}|'))
    assert '|COMPLETED|0:0|' in record
files=[report,BASE/'TGAT_CANCELLATION_NONLINEARITY.png',BASE/'TGAT_CANCELLATION_NONLINEARITY.pdf',
       BASE/'PREREG_TGAT_CANCELLATION_NONLINEARITY.md',RESULTS/'tgat_cancellation_nonlinearity_lock.json',
       RESULTS/'tgat_cancellation_nonlinearity_analysis.json',RESULTS/'tgat_cancellation_nonlinearity_audit.json',
       RESULTS/'tgat_cancellation_nonlinearity_affine_audit.json',*sorted(RUN.glob('*.py')),
       *sorted(RUN.glob('*.sh')),RUN/'tests.txt',RUN/'tests_prelock_failure.txt',RUN/'job_accounting.txt',RUN/'jobs.json']
files += [RESULTS/f'{d}_cancellation_nonlinearity_sources.tar.gz' for d in ('wikipedia','reddit')]
summary={'status':'complete','regression_tests':75,'audits':'PASS','jobs':load(RUN/'jobs.json'),
    'declared_source_assets_rechecked':files_checked,'monitor_summary_groups_checked':monitor_groups,
    'raw_cells_audited':sum(v['raw_cells_audited'] for d in audit['datasets'].values() for v in d['splits'].values()),
    'independent_analytic_readout_modes_checked':proof['readout_modes_checked'],
    'replicated_gates':analysis['replicated_gates'],
    'artifacts_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files}}
(RUN/'run_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(f'Final checks PASS: {files_checked} source/asset declarations;75 tests;{summary["raw_cells_audited"]} raw cells;772 independent analytic checks;all4jobs;reports/figures/old evidence verified.')
