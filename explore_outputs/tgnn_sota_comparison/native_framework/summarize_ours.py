"""Summarize a completed, independently replayed run without baseline claims."""
import argparse
import json
from pathlib import Path
import statistics

parser=argparse.ArgumentParser()
parser.add_argument('--run',required=True,type=Path)
args=parser.parse_args()
root=args.run.resolve()
manifest=json.loads((root/'manifest.json').read_text())
audit=json.loads((root/'posthoc_native_audit.json').read_text())
assert manifest['status']=='complete' and audit['status']=='PASS'
rows=[json.loads(x) for x in (root/'ledger.jsonl').read_text().splitlines()]
details=[json.loads(p.read_text()) for p in root.glob('*.audit.json')]
summary={'status':'complete','checkpoint_stage':manifest['checkpoint_stage'],
         'dataset':manifest['dataset'],'model':manifest['model'],'seed':manifest['seed'],
         'target_count':len(rows),'failed_targets':manifest['failed'],
         'metric':manifest['metric'],'mean_fidelity':statistics.mean(r['fidelity'] for r in rows),
         'query_standard_deviation_not_seed_std':statistics.stdev(r['fidelity'] for r in rows),
         'threshold':manifest['threshold'],
         'candidate_count_min':min(r['candidate_count'] for r in details),
         'candidate_count_max':max(r['candidate_count'] for r in details),
         'singleton_identity_max_error':max(r['singleton_identity_max_error'] for r in details),
         'independent_native_replay_max_error':audit['max_replay_error'],
         'checkpoint_sha256':manifest['checkpoint_sha256'],'targets_sha256':manifest['targets_sha256'],
         'candidate_sha256':manifest['plugin_sha256'],'sota_comparison_performed':False}
with (root/'summary.json').open('x') as stream:
    json.dump(summary,stream,indent=2)
report=f'''# Ours native execution

Checkpoint stage: **{summary['checkpoint_stage']}**. One explainer seed,
{summary['target_count']} fixed targets, {summary['failed_targets']} failures.

| Dataset | Model | Ours native fidelity+ (mean) |
|---|---|---|
| Wikipedia | TGAT | {summary['mean_fidelity']:.6f} |

Metric: absolute deletion logit change. Native budget fraction:
{summary['threshold']:.12f}, grid index20. Candidate count:
{summary['candidate_count_min']}–{summary['candidate_count_max']}; all native
computational events are eligible. This is not a probability score or the
requested five-seed SOTA comparison table.

Maximum singleton identity error: {summary['singleton_identity_max_error']:.3g}.
Independent replay: {audit['native_budget_evaluations']} native budget evaluations,
maximum saved/replayed discrepancy {audit['max_replay_error']:.3g}.

See ledger.jsonl, explanations/, per-target .audit.json files and
posthoc_native_audit.json for raw evidence. Target selection is prospectively
restricted to the actual trainer's temporal test set; the original native
selector's split mismatch is documented separately. No published baseline has
been evaluated here, so this result does not establish superiority.
'''
(root/'REPORT.md').write_text(report)
print(json.dumps(summary,indent=2))
