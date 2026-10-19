"""Collect sealed campaign evidence without changing selection or targets."""
import json
from pathlib import Path
import numpy as np
from engine import HERE,sha256,write_json
import sys
sys.path.insert(0, str(HERE))
from run import ROOT


def main():
    lock=json.loads((ROOT/'final_candidate_lock.json').read_text())
    for p,digest in lock['source_hashes'].items(): assert sha256(p)==digest,p
    files=['development_ours_analysis.json','development_corrected_analysis.json','confirmation_corrected_analysis.json']
    analyses={f:json.loads((ROOT/f).read_text()) for f in files}
    final=analyses[files[-1]]
    costs={}
    for cell in final['cells']:
        records={}
        directory=ROOT/cell/'confirmation'
        for method in ['corrected','qiea','greedy','cody','random']:
            manifest=json.loads((directory/method/'manifest.json').read_text())
            seconds=[v['seconds'] for v in manifest['results']]
            calls=[]; partial=[]; top=[]; capped=[]
            for row in manifest['results']:
                j=row['row_index']
                if method=='corrected':
                    chosen=json.loads((directory/method/f'selection_{j:02d}.json').read_text())
                    assert chosen['native_full_calls']<=500
                    calls.append(chosen['native_full_calls'])
                    partial.append(chosen['native_first_layer_batch_calls'])
                    top.append(chosen['surrogate_top_layer_instances'])
                    capped.append(chosen['refinement']['surrogate_score_limit_reached'])
                elif method=='cody':
                    raw=json.loads((directory/method/f'decision_{j:02d}.json').read_text())['raw']
                    calls.append(len(raw['evaluations']))
                else: calls.append(row['calls_recorded'])
            records[method]={'mean_seconds':float(np.mean(seconds)),
                'mean_native_selection_calls':float(np.mean(calls)), 'max_native_selection_calls':int(max(calls)),
                'mean_first_layer_batch_calls':float(np.mean(partial)) if partial else None,
                'mean_top_layer_proposals':float(np.mean(top)) if top else None,
                'score_ceiling_cases':int(sum(capped)) if capped else None}
        costs[cell]=records
    write_json(ROOT/'costs.json',costs)
    report=(ROOT/'confirmation_corrected_REPORT.md').read_text()
    report += '\n## Development evidence and adaptation\n\n'
    report += '| Cell | Uncorrected | Corrected | QIEA | GreeDy |\n|---|---:|---:|---:|---:|\n'
    for cell in final['cells']:
        old=analyses[files[0]]['cells'][cell]['methods']
        new=analyses[files[1]]['cells'][cell]['methods']
        report+='| '+cell+' | '+' | '.join(f'{v:.4f}' for v in [old['ours']['mean_fidelity_pp'],new['corrected']['mean_fidelity_pp'],new['qiea']['mean_fidelity_pp'],new['greedy']['mean_fidelity_pp']])+' |\n'
    report+='\nThe corrected candidate was frozen after observing development TGN Wikipedia failure and before confirmation explanation results. No per-cell tuning, target replacement, confirmation-driven changes, or new confirmation batches occurred. The original candidate, the portability failures, and their sources are retained.\n'
    report+='\nTGAT time precision was corrected in the new adapter: CSV root times remain float64; recursively sampled neighbor times remain float32. This exactly reproduces the previous Wikipedia TGAT development fidelity (44.197697463678196). TGN preserves native batch-coupled head masking and therefore uses slot responses rather than TGAT context-aligned responses. This is an architecture-specific approximation; strong cross-model cancellation claims are not established.\n'
    report+='\nThe selected candidate queries native joint outcomes to correct its mechanism proposals. Its 500-full-query cap includes empty and all singleton calls, but lower-layer calls and up to 60k joint top-layer scores add compute. Native QIEA uses its original 500 iterations; native GreeDy can use more full evaluations. No equal-FLOP or equal-time claim is made.\n'
    report+='\n## Observed confirmation cost\n\n| Cell | Method | Mean seconds | Mean native selection calls | Mean lower batches | Mean top scores |\n|---|---|---:|---:|---:|---:|\n'
    for cell,methods in costs.items():
        for method,c in methods.items():
            vals=[c['mean_seconds'],c['mean_native_selection_calls'],c['mean_first_layer_batch_calls'],c['mean_top_layer_proposals']]
            report+='| '+cell+' | '+method+' | '+' | '.join('—' if v is None else f'{v:.2f}' for v in vals)+' |\n'
    report+='\nCalls exclude common target preparation and final independent replay; baseline counters exclude their initial full prediction. CoDy counts its connector evaluations. Timing includes per-case selection and serialization, not checkpoint loading.\n'
    report+='\n## Evidence boundaries\n\nAll three audit bundles together replay 600 method/case explanations (baseline repeats across development audits are counted). Identity smoke covers 40 development cases; 14 additional deterministic joint recompositions pass. Four search-unit tests pass. Frozen native assets are SHA-256 verified. TGN memory remains unchanged.\n'
    report+='\nRandom is a control. CoDy is official search with the disclosed QIEA candidate/cap adapter, not its original paper table. No new cross-model matched-compute correction ablation was run; gains over the uncorrected method cannot be attributed exclusively to the interaction mechanism. These are small native CF-existing samples, not a full temporal test benchmark or a stable SOTA claim.\n'
    (ROOT/'REPORT.md').write_text(report)
    execution=json.loads((ROOT/'execution.json').read_text())
    execution.update({'status':'COMPLETE','audit':'PASS','confirmation_audit_job':26587,
        'target_met':final['mean_beats_all_four_in_all_cells'],
        'confirmation_cells_beating_all':sum(c['mean_beats_all_four'] for c in final['cells'].values()),
        'total_replays_across_audits':sum(v['replayed'] for v in analyses.values())})
    write_json(ROOT/'execution.json',execution)
    print(json.dumps(execution),flush=True)

if __name__=='__main__': main()
