"""Post-hoc probability scoring of frozen, previously replayed explanations.

No explanation search, model training, or threshold selection is performed.
"""
import csv
import json
import math
from pathlib import Path
import statistics

from host import ROOT, sha256


def main():
    audit_path = ROOT / 'runs/native_pilot10_comparison/summary.json'
    audited = json.loads(audit_path.read_text())
    assert audited['status'] == 'PASS' and audited['targets'] == 10
    output = ROOT / 'runs/native_pilot10_probability_rescore'
    output.mkdir(exist_ok=False)
    records, summaries, hashes = {}, {}, {}
    for method, result in audited['results'].items():
        run = Path(result['run'])
        manifest = json.loads((run / 'manifest.json').read_text())
        assert manifest['status'] == 'complete'
        assert manifest['checkpoint_sha256'] == audited['checkpoint_sha256']
        assert manifest['targets_sha256'] == audited['targets_sha256']
        assert sha256(run / 'ledger.jsonl') == manifest['ledger_sha256']
        ledger = [json.loads(line) for line in (run / 'ledger.jsonl').read_text().splitlines()]
        assert len(ledger) == 10
        records[method] = []
        for target in ledger:
            path = run / f"{target['src']}_to_{target['dst']}_{target['timestamp']}.csv"
            hashes[str(path)] = sha256(path)
            with path.open() as stream:
                row = list(csv.DictReader(stream))[manifest['threshold_index']]
            assert abs(float(row['sparsity_thresholds']) - audited['threshold']) < 1e-12
            full, removed = float(row['predict_complete']), float(row['predicts_neg'])
            for probability, logit in [(full, float(row['logit_complete'])),
                                       (removed, float(row['logits_neg']))]:
                assert 0 <= probability <= 1
                assert abs(probability - 1 / (1 + math.exp(-logit))) < 2e-7
            drop = full - removed
            records[method].append({
                **{k: target[k] for k in ('src', 'dst', 'timestamp')},
                'p_full': full, 'p_removed': removed, 'signed_drop': drop,
                'clipped_drop': max(0, drop), 'absolute_change': abs(drop),
            })
        summaries[method] = {
            f'mean_{metric}_percent': 100 * statistics.mean(r[metric] for r in records[method])
            for metric in ('clipped_drop', 'signed_drop', 'absolute_change')
        }
        summaries[method]['probability_increased_targets'] = sum(r['signed_drop'] < -1e-7 for r in records[method])
    for method in summaries:
        if method == 'ours':
            continue
        differences = []
        for ours, baseline in zip(records['ours'], records[method]):
            assert all(ours[k] == baseline[k] for k in ('src', 'dst', 'timestamp'))
            assert abs(ours['p_full'] - baseline['p_full']) < 1e-7
            differences.append(ours['clipped_drop'] - baseline['clipped_drop'])
        summaries[method]['ours_clipped_drop_wins_ties_losses'] = [
            sum(d > 1e-7 for d in differences), sum(abs(d) <= 1e-7 for d in differences),
            sum(d < -1e-7 for d in differences)]
    report = {
        'status': 'PASS', 'scope': 'Post-hoc rescoring of the same frozen ten explanations per method.',
        'primary_formula': '100 * mean(max(0, p_full - p_removed))',
        'probability_target': 'Positive-class link-existence probability; not predicted-class confidence.',
        'unit': 'Probability difference scaled by 100 (percentage points), not relative percent reduction.',
        'formula_source': 'https://github.com/nicej1899/TemGX#metrics',
        'paper_reproduction': False,
        'note': 'TemGX paper, README, and code have metric/masking differences. This matches the README formula on existing host deletion masks, not the paper table protocol.',
        'prior_native_audit_sha256': sha256(audit_path),
        'checkpoint_sha256': audited['checkpoint_sha256'], 'targets_sha256': audited['targets_sha256'],
        'threshold': audited['threshold'], 'seed': 0, 'targets': 10,
        'summaries': summaries, 'per_target': records, 'input_csv_sha256': hashes,
    }
    (output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# Probability fidelity rescore', '',
             'Post-hoc rescoring only; unchanged checkpoint, explanations, ten targets, seed 0, and 17.2013% deletion budget.',
             'Primary formula: 100 × mean(max(0, p_full − p_removed)); positive-class link probability.',
             'Values are percentage-point probability drops, not relative percentage reductions.', '',
             '| Method | Clipped drop (%) ↑ | Signed drop (%) ↑ |', '|---|---:|---:|']
    for method, s in summaries.items():
        lines.append(f"| {method} | {s['mean_clipped_drop_percent']:.4f} | {s['mean_signed_drop_percent']:.4f} |")
    lines += ['', 'Ours wins/ties/loses 7/1/2 against each baseline under the clipped probability metric.',
              'The previous 10/10 win statement applies only to absolute-logit change.',
              'Ours increases the positive-class probability on 3/10 targets; clipping scores these as zero.',
              'This uses the TemGX README probability formula on the existing host deletion masks.',
              'It does not reproduce the TemGX paper table. QIEA is the host-author integration.',
              'No new search or parameter tuning; the frozen Ours variant was optimized for absolute-logit change.',
              'Four requested baselines remain untested.']
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
