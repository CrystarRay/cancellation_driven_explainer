"""Final read-only audits and artifact manifest, after report/figures are final."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy as np

from bridge import HERE, PARENT, read, write, sha

assert read(HERE / 'EVALUATION_AUDIT.json')['passed']
assert read(HERE / 'ANALYSIS_AUDIT.json')['passed']
assert read(HERE / 'INDEPENDENT_SVD_AUDIT.json')['passed']
for lock in ('SOURCE_LOCK.json', 'DEPENDENCIES_LOCK.json'):
    for path, expected in read(HERE / lock).items():
        assert sha(Path(path)) == expected, path
protocol = read(HERE / 'PROTOCOL.json')
assert sha(Path(protocol['checkpoint'])) == protocol['checkpoint_sha256']
assert sha(PARENT / 'initial.pt') == protocol['initial_sha256']
assert sha(HERE / 'PLAN.md') == protocol['plan_sha256']
parent_files = read(PARENT / 'MANIFEST.json')['files']
for name, metadata in parent_files.items():
    assert sha(PARENT / name) == metadata['sha256'], name
counts = 0
for case in protocol['cases']:
    cache = HERE / 'evaluation' / (case['id'] + '.npz')
    metadata = read(cache.with_suffix('.json'))
    assert sha(cache) == metadata['npz_sha256']
    arrays = np.load(cache)
    for name in arrays.files:
        assert arrays[name].shape == (256,) and np.isfinite(arrays[name]).all()
        counts += 256
assert (HERE / 'results.png').stat().st_size > 1000
assert (HERE / 'results.pdf').stat().st_size > 1000
tracked_diff = subprocess.check_output(['git', 'diff', '--name-only'], text=True).strip()
assert not tracked_diff, tracked_diff
write(HERE / 'FINAL_AUDIT.json', {'passed': True, 'prior_geometry_artifacts_unchanged': len(parent_files),
    'evaluated_arrays_finite_entries': counts, 'checkpoint_identity': True,
    'source_and_dependency_locks': True, 'tracked_repository_files_changed': False})
files = {str(p.relative_to(HERE)): {'bytes': p.stat().st_size, 'sha256': sha(p)}
         for p in sorted(HERE.rglob('*')) if p.is_file() and p.name != 'MANIFEST.json'}
write(HERE / 'MANIFEST.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'complete', 'files': files, 'final_audit': 'FINAL_AUDIT.json',
    'tracked_repository_files_changed': False})
print({'passed': True, 'artifacts': len(files), 'prior_unchanged': len(parent_files)})
