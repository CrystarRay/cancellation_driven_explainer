"""Complete tables, a standalone figure, and explicit comparability limitations."""
import json
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
LABELS={'agop_rank8':'AGOP rank8','agop_full':'Full AGOP','agop_rank1':'AGOP rank1',
 'memory_diagonal':'Memory diagonal','mean_joint':'Mean-gradient joint','single_joint':'Single-gradient joint',
 'mean_abs_event':'Mean absolute event response','rms_event':'RMS event response',
 'read_context_only':'Read-context only','singleton_native':'Native singleton top-k',
 'recency':'Recency','random':'Random (exact mean)','oracle':'Exhaustive oracle (KL)',
 'memexplainer_host_adapted':'MemExplainer adapted',
 'tempme_adapted_smalltrain':'TempME adapted (128 training pairs)',
 'tgnnexplainer_mcts_replay':'TGNNExplainer adapted (original reward)',
 'tgnnexplainer_mcts_kl_adapted':'TGNNExplainer adapted (KL reward)'}
ORDER=['agop_rank8','agop_full','mean_joint','memexplainer_host_adapted','tempme_adapted_smalltrain',
       'tgnnexplainer_mcts_replay','tgnnexplainer_mcts_kl_adapted','agop_rank1','memory_diagonal',
       'single_joint','mean_abs_event','rms_event','read_context_only','singleton_native','recency','random','oracle']

def read(path): return json.loads(path.read_text())

def main():
    aggregate=pd.read_csv(HERE/'aggregate_table.csv')
    full=pd.read_csv(HERE/'full_table.csv')
    paired=pd.read_csv(HERE/'paired_contrasts.csv')
    primary=aggregate[aggregate.retained==4].set_index('method')
    audit=read(HERE/'EVALUATION_AUDIT.json'); mem=read(HERE/'mem/AUDIT.json')
    temp=read(HERE/'tempme/TRAINING_LOG.json')
    coverage=[len(read(p)['covered_candidates']) for p in (HERE/'tempme').glob('*.json') if p.stem[0].isdigit()]
    times={}
    for folder in ('tgnn','tgnn_kl'):
        records=[read(p) for p in (HERE/folder).glob('*.json')]
        times[folder]={'seconds':sum(r['seconds'] for r in records),
            'queried_subsets':sum(len(r['visited']) for r in records)}
    lines=['# External explanation comparison on the frozen memory-event pilot','',
      'All three requested external method families were executed on the same frozen Wikipedia/TGN query task, using disclosed host/protocol adaptations. These are **adapted pilot baselines, not official paper reproductions**.','',
      'Twenty queries; eight candidate historical events per query; retain 2/4/6 (4 primary). All other history and the initial memory prefix remain fixed. Removed events are absent from memory replay and neighbor lookup. Lower probability difference and Bernoulli KL(original || selected) are better.','',
      '## Primary: retain 4 of 8','',
      '| Method | Mean probability difference ↓ | Mean KL ↓ |','|---|---:|---:|']
    for method in ORDER:
        row=primary.loc[method]
        lines.append(f"| {LABELS[method]} | {row.probability_difference:.9f} | {row.kl:.9g} |")
    lines += ['', '## All budgets: mean probability difference','',
      '| Method | Keep 2 | Keep 4 | Keep 6 |','|---|---:|---:|---:|']
    pivot=aggregate.pivot(index='method',columns='retained',values='probability_difference')
    for method in ORDER:
        lines.append('| '+LABELS[method]+' | '+' | '.join(f'{pivot.loc[method,k]:.9f}' for k in (2,4,6))+' |')
    lines += ['', '## Paired primary comparisons','',
      'Wins/ties/losses below are for AGOP rank8, using per-query probability difference and tolerance1e-12. Mean differences alone can be driven by a few cases.','',
      '| Comparator | AGOP wins | Ties | AGOP losses | Mean AGOP minus comparator |',
      '|---|---:|---:|---:|---:|']
    for row in paired[paired.retained==4].itertuples():
        lines.append(f'| {LABELS[row.method]} | {row.agop_wins} | {row.ties} | {row.agop_losses} | {row.mean_agop_minus_other:.9f} |')
    lines += ['', '## What was actually run','',
      '- **MemExplainer adapted:** official GRU LRP, attention/merge LRP, memory backtracking, depth5/no pruning, official normalization, and conditional KL subset optimization. The native MemExplainer architecture failed the initial same-weight forward check. The adapter uses this host’s raw-memory source residual, recursive edge-time cutoff, padding placement and finite-mask/head convention. It uses float64 attribution ratios and unmasked q/k dot-product normalization while preserving native masked attention probabilities. Batch-index backtracking follows actual pre-batch memories. Nonpanel/prefix residual is fixed. These substantive adaptation details preclude calling the result an official reproduction. See MEM_HOST_PROTOCOL.md.',
      '- **TempME adapted:** official motif neural network, three-event motif sampler, concrete masks, BCE predicted-class loss and empirical-prior KL. No compatible trained explainer was found locally. Trained 30 epochs on128 past-only pairs, validated on32 disjoint past-only pairs, all before the evaluation window. This is substantially smaller than full-data training. Native attention weights are gated after softmax, with max event scores across endpoint motifs. Selection uses the same eight candidate IDs; events absent from sampled motifs receive zero, ties use event ID. See TEMPME_PROTOCOL.md.',
      '- **TGNNExplainer adapted, original reward:** official MCTS and released Wikipedia/TGN MLP navigator,100 rollouts,c_puct10. Candidate sets/cardinality and history replay follow this pilot. Synthetic target queries have no observed target-edge feature, so the navigator uses the zero padding feature. Original signed-logit reward can favor a changed, more confident prediction; this differs from absolute probability/KL preservation.',
      '- **TGNNExplainer adapted, KL reward:** identical search with reward=-KL, added before viewing external evaluation outcomes as an objective-alignment control. It is an adapted diagnostic, not the original method objective.',
      '', '## Verification and cost','',
      f'- MemExplainer adapter: exact final memory and last-update state; all20 full-query logits match within {max(x["error"] for x in mem["parity"]):.3g}. Maximum topology/decoder attribution conservation error before memory backtracking is {max(abs(x["conservation"]) for x in mem["parity"]):.3g}. The untraced initial memory remains a fixed residual; the sum over window-event attributions alone need not equal the complete logit.',
      '- Four synthetic attention cases (unmasked, partially masked, fully masked, mixed) verify forward parity and contribution-column conservation. TempME adapter passes three all-one exact-forward checks and three directional finite differences.',
      f'- All240 external method/query/budget selections locked before reading exhaustive subset outcomes. Independently reran {audit["native_runs"]} distinct selected histories with the audited memory-update shortcut and native query forward; {audit["full_native_runs"]} primary selections for the first fixed query additionally used full native embedding/update replay. All logits exactly matched the prior cache. Also checked all {audit["visited_outcome_checks"]} MCTS queried-history logits against that independent cache. The parent experiment already checked60 full native histories. An initially redundant full replay of every new selection was stopped after two completed queries (19 histories); its log is preserved.',
      f'- MemExplainer adaptation run: {mem["total_seconds"]:.2f}s including shared window attribution setup. TempME training/validation: {temp["seconds"]:.2f}s; selected epoch{temp["best_epoch"]} by validation loss. These are single CPU runs, not a controlled runtime benchmark.',
      f'- TGNNExplainer original-reward search: {times["tgnn"]["seconds"]:.2f}s, {times["tgnn"]["queried_subsets"]} queried subsets. KL search: {times["tgnn_kl"]["seconds"]:.2f}s, {times["tgnn_kl"]["queried_subsets"]} queried subsets. Both methods genuinely replayed these histories; the exhaustive outcomes were not supplied during search.',
      f'- TempME motif coverage: mean{np.mean(coverage):.2f}/8 candidates (range{min(coverage)}–{max(coverage)}). This is a material restriction in this panel, whose design includes events outside the direct query neighbor trace.',
      '', '## Interpretation limits','',
      'The comparison establishes performance of these particular adapted implementations in the existing small conditional panel. It does not establish paper-level superiority over MemExplainer, TempME or TGNNExplainer. The panel was originally designed for the AGOP pilot, noncandidate history remains available, there are only five anchors, and the underlying cases were previously inspected. There is one explainer-training/search seed; query rows are not independent population samples. Methods have unequal inference query budgets and training resources.',
      '', 'The original AGOP experiment retained its two finite-difference problem queries (56/60 predefined checks passed); all20 remain in this comparison. No case is removed using external method results. Full AGOP and rank8 remain identical on the primary budget; gains over signed mean-gradient joint still come from only two queries.','',
      '## Artifacts','',
      '- external_table.csv:240 new method/query/budget rows.',
      '- full_table.csv:1020 rows, including every prior baseline and oracle.',
      '- aggregate_table.csv and paired_contrasts.csv: all methods and budgets.',
      '- comparison.png / comparison.pdf: probability/KL curves.',
      '- SELECTION_LOCK.json, SOURCE_LOCK.json, EXTERNAL_SOURCES.json, EVALUATION_AUDIT.json and MANIFEST.json: selections, source provenance, replay checks and artifact hashes.',
      '- Failed import/parity/conservation attempts and logs remain available; they are not included in numerical method comparisons.','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    shown=['agop_rank8','mean_joint','memexplainer_host_adapted','tempme_adapted_smalltrain',
           'tgnnexplainer_mcts_replay','tgnnexplainer_mcts_kl_adapted','random','oracle']
    plt.rcParams.update({'font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,metric,label in zip(axes,['probability_difference','kl'],['Mean probability difference ↓','Mean KL(original || retained) ↓']):
        for method in shown:
            data=aggregate[aggregate.method==method].sort_values('retained')
            ax.plot(data.retained,np.maximum(data[metric],1e-10),marker='o',label=LABELS[method])
        ax.set_yscale('log'); ax.set_xticks([2,4,6]); ax.set_xlabel('Retained candidates (out of 8)')
        ax.set_ylabel(label); ax.grid(alpha=.2)
    fig.suptitle('Conditional Wikipedia/TGN pilot · 20 queries · External methods are host adaptations')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    fig.tight_layout(); fig.savefig(HERE/'comparison.png',dpi=160,bbox_inches='tight')
    fig.savefig(HERE/'comparison.pdf',bbox_inches='tight'); plt.close(fig)
    (HERE/'COSTS.json').write_text(json.dumps({'mem_seconds':mem['total_seconds'],
         'tempme_training_seconds':temp['seconds'],'mcts':times},indent=2)+'\n')
    print(primary.loc[ORDER,['probability_difference','kl']].to_string())

if __name__=='__main__': main()
