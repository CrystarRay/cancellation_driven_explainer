"""Aggregate tangent errors with one structural probe as the unit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = ROOT / 'tables'
    records = pd.concat([pd.read_csv(p) for p in sorted(base.glob('test_states_*.csv'))])
    records['probe'] = np.where(records.coordinate == -1, 'whole_row', 'singleton')
    norm_columns = ['actual_norm', 'tangent_norm', 'error_norm', 'small_dose_error_norm']
    keys = ['category', 'seed', 'query', 'event', 'coordinate', 'probe']
    squared = records.assign(**{col: records[col].pow(2) for col in norm_columns})
    probes = squared.groupby(keys)[norm_columns].sum().pow(.5).reset_index()
    probes['relative_finite_error'] = probes.error_norm / probes.actual_norm.where(probes.actual_norm > 1e-15)
    denominator = 0.01 * probes.tangent_norm
    probes['relative_small_error_over_tangent'] = probes.small_dose_error_norm / denominator.where(denominator > 1e-15)
    probes.to_csv(base / 'state_tangent_per_probe.csv', index=False)
    # Each full-row probe and each singleton probe contributes once regardless of path multiplicity.
    levels = pd.concat([probes, probes.assign(category='pooled')])
    summary = levels.groupby(['category', 'probe']).agg(
        probes=('coordinate', 'size'),
        measurable=('relative_finite_error', 'count'),
        median_finite_relative_error=('relative_finite_error', 'median'),
        median_small_error_over_tangent=('relative_small_error_over_tangent', 'median')
    ).reset_index()
    summary.to_csv(base / 'state_tangent_summary.csv', index=False)
    manifests = []
    for seed in [11, 29, 47]:
        cost = json.loads((ROOT / 'contexts' / f'seed{seed}' / 'test_cost.json').read_text())
        manifests.append(cost['checkpoint'])
    (ROOT / 'CHECKPOINT_MANIFEST.json').write_text(json.dumps(manifests, indent=2) + '\n')


if __name__ == '__main__':
    main()
