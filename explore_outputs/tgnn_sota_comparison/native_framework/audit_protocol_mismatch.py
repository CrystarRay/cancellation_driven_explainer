"""Reassess frozen explanations under retention and deletion metrics.

Diagnostic only: no explanation generation, tuning, or new targets.
"""
import json
from pathlib import Path
import random

import numpy as np
import torch

from host import ROOT, load_host, sha256


def main():
    prior = ROOT / 'runs/native_pilot10_comparison/summary.json'
    comparison = json.loads(prior.read_text())
    output = ROOT / 'runs/native_pilot10_protocol_audit'
    output.mkdir(exist_ok=False)
    anchor_path = Path(comparison['results']['ours']['run'])
    anchor = json.loads((anchor_path / 'manifest.json').read_text())
    checkpoint = Path(anchor['model_config']['trained_model_path'])
    assert sha256(checkpoint) == comparison['checkpoint_sha256']
    native, config = load_host('Wikipedia', 'cpu', checkpoint,
        Path('/home/chenruizhang/projects/LLM_Counterfactual_for_gnn/cleaner_pipline_for_tgat/data/wikipedia'))
    torch.set_num_threads(1)
    model, full, _, _, _, sampler, _, _ = native.load_model_and_data()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    mean_values, mean_times = native.compute_default_values(
        full, sampler.edge_features.detach().cpu().numpy())
    results, input_hashes = {}, {}
    for method, info in comparison['results'].items():
        path = Path(info['run'])
        manifest = json.loads((path / 'manifest.json').read_text())
        assert manifest['checkpoint_sha256'] == comparison['checkpoint_sha256']
        assert manifest['targets_sha256'] == comparison['targets_sha256']
        assert sha256(path / 'ledger.jsonl') == manifest['ledger_sha256']
        rows = [json.loads(line) for line in (path / 'ledger.jsonl').read_text().splitlines()]
        assert len(rows) == 10 and all(r['status'] == 'ok' for r in rows)
        for mode in ('zero', 'mean'):
            metrics = []
            folder = output / method / mode
            folder.mkdir(parents=True)
            for target in rows:
                name = f"{target['src']}_to_{target['dst']}_{target['timestamp']}.npz"
                explanation = path / 'explanations' / name
                assert sha256(explanation) == target['explanation_sha256']
                input_hashes[str(explanation)] = sha256(explanation)
                frame = native.evaluate_file(name, str(path / 'explanations'), model, sampler, full,
                    mean_delta_timings=mean_times if mode == 'mean' else None,
                    mean_values=mean_values if mode == 'mean' else None)
                assert abs(float(frame.iloc[0].logit_complete) - target['original_logit']) < 1e-5
                if mode == 'zero':
                    assert abs(float(frame.iloc[manifest['threshold_index']].fidelity_plus_logit) - target['fidelity']) < 1e-5
                frame['retention_probability_fidelity'] = -np.abs(frame.predict_complete - frame.predicts_pos)
                frame['deletion_clipped_probability_drop'] = np.maximum(0, frame.predict_complete - frame.predicts_neg)
                frame.to_csv(folder / name.replace('.npz', '.csv'), index=False)
                at = frame.iloc[manifest['threshold_index']]
                coalitions = np.load(explanation, allow_pickle=True)['explanations']
                n = int(np.max(np.count_nonzero(coalitions, axis=1)))
                counts = np.count_nonzero(coalitions, axis=1)
                k = int(max(counts[counts <= n * manifest['threshold']], default=0))
                metrics.append({
                    **{key: target[key] for key in ('src', 'dst', 'timestamp')},
                    'retention_fidelity': float(at.retention_probability_fidelity),
                    'retention_auc': float(np.trapezoid(frame.retention_probability_fidelity, frame.sparsity_thresholds)),
                    'deletion_clipped_drop': float(at.deletion_clipped_probability_drop),
                    'actual_selected_count': k, 'candidate_count': n,
                })
            results[f'{method}/{mode}'] = {
                'mean_retention_fidelity': float(np.mean([r['retention_fidelity'] for r in metrics])),
                'mean_retention_auc': float(np.mean([r['retention_auc'] for r in metrics])),
                'mean_deletion_clipped_drop': float(np.mean([r['deletion_clipped_drop'] for r in metrics])),
                'targets': metrics,
            }
            print(method, mode, {k: v for k, v in results[f'{method}/{mode}'].items() if k != 'targets'}, flush=True)
    payload = {
        'status': 'PASS', 'claim_status': 'Prior original-baseline superiority claim withdrawn.',
        'scope': 'Protocol diagnostic on frozen explanations; not paper-number reproduction.',
        'retention_formula': '-abs(p_full - p_retained)',
        'deletion_formula': 'max(0,p_full - p_without_selected)',
        'metric_source': 'https://arxiv.org/html/2604.24078#S6.SS1',
        'prior_comparison_sha256': sha256(prior), 'input_explanation_sha256': input_hashes,
        'checkpoint_sha256': sha256(checkpoint), 'targets_sha256': comparison['targets_sha256'],
        'threshold': comparison['threshold'], 'native_budget_points_replayed': 3120,
        'results': results,
    }
    (output / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n')


if __name__ == '__main__':
    main()
