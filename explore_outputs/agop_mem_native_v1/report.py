import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from native import HERE, SOURCE, write, sha


def main():
    table=pd.read_csv(HERE/'full_table.csv')
    metrics=['probability_difference','kl','logit_difference']
    aggregate=table.groupby(['protocol','method','budget'])[metrics].mean().reset_index()
    aggregate.to_csv(HERE/'aggregate_table.csv',index=False)
    native=[json.loads(p.read_text()) for p in sorted((HERE/'native').glob('*.json'))]
    fits=[json.loads(p.read_text()) for p in sorted((HERE/'selections').glob('*.json'))]
    model=json.loads((HERE/'MODEL.json').read_text())
    fd=json.loads((HERE/'FINITE_DIFFERENCES.json').read_text())
    pairs=[]
    for protocol in ('strict','official_memory_only'):
        for budget in range(1,6):
            sub=table[(table.protocol==protocol)&(table.budget==budget)].pivot(index='case',columns='method',values='probability_difference')
            for comparator in ('memexplainer_native','mean_gradient','agop_full','recency'):
                d=sub.agop_rank8-sub[comparator]
                pairs.append({'protocol':protocol,'budget':budget,'comparator':comparator,
                    'agop_wins':int((d<-1e-12).sum()),'ties':int((abs(d)<=1e-12).sum()),'agop_losses':int((d>1e-12).sum()),
                    'mean_difference':float(d.mean())})
    pd.DataFrame(pairs).to_csv(HERE/'paired_comparisons.csv',index=False)
    candidates=[len(x['contributions']) for x in native]
    lines=['# Independent AGOP versus native MemExplainer attribution','',
        'Native MemExplainer topology attribution, memory-backtracking, normalization and decoder attribution are unchanged. The host is the official one-layer graph-sum TGN trained by its original script/configuration. The original scalar-KL subset objective is solved by a verified exact finite search instead of unavailable MOSEK. This is a native-attribution comparison under a new shared evaluation protocol, not an untouched full-script/paper reproduction.','',
        f"Twenty locked positive test links, twenty distinct source nodes; candidate counts min/mean/max = {min(candidates)}/{np.mean(candidates):.2f}/{max(candidates)}. Candidates are the complete native attribution support, shared with AGOP. Retain1–5; primary3. All unselected history is removed from memory replay. Earlier warm-up memory is not kept in selected-history evaluation.",'',
        f"Official-config training completed {model['epochs_completed']} epochs, selected epoch {model['best_epoch']} by validation AP={model['validation_ap']:.6f}; official-script test AP={model['native_training_test_ap']:.6f}. The supplied training config uses only100 batches per epoch; training became unstable after the early best epoch. These results are conditional on this checkpoint and do not establish a strong trained benchmark.",'',
        '## Mean probability difference (lower is better)','']
    for protocol in ('strict','official_memory_only'):
        lines += [f'### {protocol}','',
            'Strict filters both replay and neighbor lookup. Official-memory-only keeps the original neighbor lookup while replaying selected events.' if protocol=='strict' else 'This secondary intervention follows the original script’s neighbor-lookup behavior; it is not strict event removal.','',
            '|Method|Keep1|Keep2|Keep3|Keep4|Keep5|','|---|---:|---:|---:|---:|---:|']
        for method in ('agop_rank8','agop_full','mean_gradient','memexplainer_native','recency'):
            a=aggregate[(aggregate.protocol==protocol)&(aggregate.method==method)].sort_values('budget')
            lines.append('|'+method+'|'+'|'.join(f'{v:.9g}' for v in a.probability_difference)+'|')
        lines+=['','Primary keep3:','', '|Method|Probability difference|KL|Logit difference|','|---|---:|---:|---:|']
        for _,r in aggregate[(aggregate.protocol==protocol)&(aggregate.budget==3)].iterrows():
            lines.append(f'|{r.method}|{r.probability_difference:.9g}|{r.kl:.9g}|{r.logit_difference:.9g}|')
        lines+=['','AGOP rank8 paired comparisons at keep3:','', '|Comparator|Wins|Ties|Losses|','|---|---:|---:|---:|']
        for p in pairs:
            if p['protocol']==protocol and p['budget']==3:
                lines.append(f"|{p['comparator']}|{p['agop_wins']}|{p['ties']}|{p['agop_losses']}|")
        lines+=['']
    checks=[x['checks'] for x in native]
    lines+=['## Qualification and limitations','',
        f"- Native attribution/prediction maximum logit discrepancy: {max(abs(x['decoder_forward_error']) for x in checks):.3g}.",
        f"- Maximum contribution conservation residual including padding: {max(abs(x['including_padding_conservation_error']) for x in checks):.6g}; after official padding-event removal: {max(abs(x['logit_conservation_error']) for x in checks):.6g}. Do not treat the latter as guaranteed zero.",
        f"- Native ordinary-autograd directional differences: {fd['passed']}/{fd['total']} passed the predeclared tolerance. No attention-gradient patch was applied.",
        '- The random-weight smoke assertion on conservation after padding-event removal failed and is preserved in qualify.log/NATIVE_QUALIFICATION.json. The native code discards event0; subsequent reporting distinguishes pre/post-padding residual rather than modifying attribution.',
        '- Native source files remain unchanged. Original per-query attribution body is saved verbatim. Memory-update shortcut is qualified against complete native execution; all selected-history evaluations use the complete native forward/update path.',
        '- AGOP uses actual singleton-removal memory deltas,16 context gradients, a candidate-base offset and a width128 beam. This is a local/additive approximation and approximate subset search. Finite large deletions need not match its score.',
        '- Both methods use the native candidate pool, which favors MemExplainer coverage. This compares selection/attribution on a common pool rather than independent candidate discovery. No native contribution values enter AGOP.',
        '- Official-memory-only results share the same prelocked selections as strict evaluation; AGOP was constructed for the strict primary objective, not tuned to the secondary intervention.',
        '- Twenty positive queries, one dataset/checkpoint/seed and one shared history prefix. Query rows are not independent population samples; no paper-level superiority claim is justified.',
        '- Full/rank8 and mean-gradient controls are required to distinguish geometry from simpler first-moment information. Computation budgets differ; report measured costs without claiming controlled runtime superiority.','',
        'Artifacts: full_table.csv, aggregate_table.csv, paired_comparisons.csv, comparison.png/pdf, CASES.json, MODEL.json, SELECTION_LOCK.json, SOURCE_LOCK.json, FINITE_DIFFERENCES.json, EVALUATION_AUDIT.json.','']
    (HERE/'REPORT.md').write_text('\n'.join(lines))
    costs={'native_attribution_seconds':sum(x['seconds'] for x in native),
           'native_selection_seconds':sum(x['native_selection_seconds'] for x in fits),
           'agop_shared_fit_all_three_selectors_seconds':sum(x['agop_fit_selection_seconds'] for x in fits)}
    write(HERE/'COSTS.json',costs)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    labels={'agop_rank8':'AGOP rank8','agop_full':'Full AGOP','mean_gradient':'Mean gradient',
            'memexplainer_native':'Native MemExplainer','recency':'Recency'}
    for ax,protocol in zip(axes,('strict','official_memory_only')):
        for method,label in labels.items():
            a=aggregate[(aggregate.protocol==protocol)&(aggregate.method==method)].sort_values('budget')
            ax.plot(a.budget,a.probability_difference,marker='o',label=label)
        ax.set(title='Memory + neighbor removal' if protocol=='strict' else 'Official memory-only intervention',
               xlabel='Retained events',ylabel='Mean probability difference (lower better)',xticks=range(1,6))
        ax.grid(alpha=.25)
    axes[1].legend(fontsize=8)
    fig.suptitle('Independent AGOP vs native MemExplainer attribution — 20 new test queries')
    fig.tight_layout()
    fig.savefig(HERE/'comparison.png',dpi=170);fig.savefig(HERE/'comparison.pdf');plt.close(fig)
    source_lock=json.loads((HERE/'SOURCE_LOCK.json').read_text())
    assert all(sha(SOURCE/name)==digest for name,digest in source_lock['files'].items())
    selection_lock=json.loads((HERE/'SELECTION_LOCK.json').read_text())
    assert all(sha(HERE/'selections'/name)==digest for name,digest in selection_lock['selections'].items())
    write(HERE/'FINAL_AUDIT.json',{'source_files_unchanged':len(source_lock['files']),
        'locked_queries':20,'table_rows':len(table),'finite_metrics':bool(np.isfinite(table[metrics].to_numpy()).all()),
        'selection_files_unchanged':len(selection_lock['selections']),'costs':costs})
    write(HERE/'MANIFEST.json',{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and not p.is_symlink() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts
        and 'saved_checkpoints' not in p.parts})
    print(aggregate[aggregate.budget==3].to_string(index=False))

if __name__=='__main__': main()
