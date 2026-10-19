"""Replay and compare completed ten-target, single-seed native runs."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import pandas as pd
import torch

from host import load_host, sha256
from table import COMPATIBILITY, NAMES


def audit(paths, data_folder, output):
    paths = [p.resolve() for p in paths]
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    manifests = [json.loads((p / 'manifest.json').read_text()) for p in paths]
    anchor = manifests[0]
    if anchor['method'] != 'ours':
        raise ValueError('First run must be Ours')
    records = []
    for path, manifest in zip(paths, manifests):
        assert manifest['status'] == 'complete' and manifest['checkpoint_stage'] == 'complete'
        assert manifest['seed'] == 0 and manifest['target_count'] == 10
        assert all(manifest[k] == anchor[k] for k in COMPATIBILITY)
        assert manifest['threshold'] == anchor['threshold']
        assert sha256(path / 'ledger.jsonl') == manifest['ledger_sha256']
        rows = [json.loads(x) for x in (path / 'ledger.jsonl').read_text().splitlines()]
        keys = [(r['src'], r['dst'], r['timestamp']) for r in rows]
        assert len(rows) == len(set(keys)) == 10 and all(r['status'] == 'ok' for r in rows)
        records.append({k: r for k, r in zip(keys, rows)})
        assert set(records[-1]) == set(records[0])
    assert len({m['method'] for m in manifests}) == len(manifests)
    checkpoint = Path(anchor['model_config']['trained_model_path'])
    assert sha256(checkpoint) == anchor['checkpoint_sha256']
    native, _ = load_host(anchor['dataset_config'], 'cpu', checkpoint, data_folder.resolve())
    torch.set_num_threads(1)
    model, full, _, _, _, sampler, _, _ = native.load_model_and_data()
    results = {}
    for path, manifest, rows in zip(paths, manifests, records):
        max_error = 0.0
        for key, row in rows.items():
            assert abs(row['original_logit'] - records[0][key]['original_logit']) < 1e-5
            name = f"{row['src']}_to_{row['dst']}_{row['timestamp']}.npz"
            explanation = path / 'explanations' / name
            assert sha256(explanation) == row['explanation_sha256']
            saved = np.load(explanation, allow_pickle=True)['explanations']
            _, _, src_graph, dst_graph = native.get_prediction(
                model, sampler, np.array([row['src']]), np.array([row['dst']]),
                np.array([row['timestamp']]))
            events = np.unique(np.concatenate([src_graph.get_events().ravel(), dst_graph.get_events().ravel()]))
            assert saved.ndim == 2 and np.isfinite(saved).all()
            assert np.isin(saved, np.append(events, 0)).all()
            for coalition in saved:
                ids = coalition[coalition != 0]
                assert len(ids) == len(np.unique(ids))
            replay = native.evaluate_file(name, str(path / 'explanations'), model, sampler, full)
            prior = pd.read_csv(path / name.replace('.npz', '.csv'))
            for col in ['logit_complete', 'logits_pos', 'logits_neg', 'fidelity_plus_logit']:
                error = float(np.max(np.abs(replay[col].values - prior[col].values)))
                assert error < 1e-5, (path, name, col, error)
                max_error = max(max_error, error)
            assert abs(float(replay.iloc[anchor['threshold_index']].fidelity_plus_logit) - row['fidelity']) < 1e-5
        deltas = [records[0][k]['fidelity'] - rows[k]['fidelity'] for k in rows]
        results[manifest['method']] = {
            'mean_fidelity': statistics.mean(r['fidelity'] for r in rows.values()),
            'ours_mean_difference': statistics.mean(deltas),
            'ours_target_wins': sum(d > 1e-5 for d in deltas),
            'max_native_replay_error': max_error,
            'run': str(path), 'native_evaluations_replayed': 520,
        }
    required = ['temgx', 'tempme', 'tgnn', 'cody', 'shapley_event']
    missing = [m for m in required if m not in results]
    comparisons = [v['ours_mean_difference'] > 0 for m, v in results.items() if m != 'ours']
    payload = {
        'status': 'PASS', 'targets': 10, 'seed': 0, 'metric': anchor['metric'],
        'threshold': anchor['threshold'], 'checkpoint_sha256': anchor['checkpoint_sha256'],
        'targets_sha256': anchor['targets_sha256'], 'results': results,
        'ours_beats_completed_baselines': bool(comparisons) and all(comparisons),
        'missing_requested_baselines': missing,
        'ours_beats_all_requested_baselines': not missing and all(comparisons),
        'scope': 'Exploratory ten-target single-seed comparison; no generalization claim.',
    }
    output.mkdir(parents=True)
    (output / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n')
    methods = ['ours', *required, 'qiea']
    values = [f"{results[m]['mean_fidelity']:.6f}" if m in results else 'Not run' for m in methods]
    lines = ['# Ten-target pilot', '', 'Native absolute-logit Fidelity+, higher is better; seed 0.',
             'Same Wikipedia TGAT checkpoint and ten held-out targets; deletion budget 17.2013%.', '',
             '| Dataset | Model | ' + ' | '.join(NAMES[m] for m in methods) + ' |',
             '|---|---|' + '---:|' * len(methods),
             '| Wikipedia | TGAT | ' + ' | '.join(values) + ' |']
    lines += ['', 'Every reported result passed fresh native replay over all 520 evaluation points.',
              'Missing methods are not counted as defeats; this is not a complete SOTA comparison.',
              'TGNNSHAP is native; QIEA-TGX uses the TGNNSHAP authors’ integration.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--data-folder', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    audit(args.runs, args.data_folder, args.output)
