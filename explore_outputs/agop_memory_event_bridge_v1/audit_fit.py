"""Independently verify Gram/eigh scores using direct SVD."""
import numpy as np
from bridge import HERE, read, write, all_removed, sha

records = []
for case in read(HERE / 'PROTOCOL.json')['cases']:
    path = HERE / 'fit' / (case['id'] + '.npz')
    x = np.load(path)
    g, delta, direct = x['gradients'], x['singleton_memory_delta'], x['singleton_read_context']
    left, singular, right = np.linalg.svd(g, full_matrices=False)
    rank = min(8, int(np.sum(singular ** 2 > singular[0] ** 2 * 1e-12)))
    response = (delta @ right[:rank].T * singular[:rank]) @ left[:, :rank].T + direct[:, None]
    independent = np.mean((all_removed() @ response) ** 2, axis=1)
    error = float(np.max(np.abs(independent - x['score_agop_rank8'])))
    np.testing.assert_allclose(independent, x['score_agop_rank8'], atol=1e-9, rtol=1e-7)
    archived = HERE / 'failed_orthogonality_attempt' / 'fit' / path.name
    same = None
    if archived.exists():
        old = np.load(archived)
        for key in ('gradients', 'singleton_memory_delta', 'singleton_read_context', 'singleton_logits',
                    'context_masks', 'context_logits', 'original'):
            np.testing.assert_array_equal(old[key], x[key])
        same = True
    records.append({'query': case['id'], 'rank': rank, 'svd_score_max_error': error,
                    'archived_raw_arrays_identical': same})
write(HERE / 'INDEPENDENT_SVD_AUDIT.json', {'passed': True, 'cases': records,
      'checked_subset_scores': len(records) * 256, 'source_sha256': sha(HERE / 'audit_fit.py')})
print({'passed': True, 'cases': len(records), 'max_error': max(x['svd_score_max_error'] for x in records)})
