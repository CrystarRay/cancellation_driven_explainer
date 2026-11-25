"""Assemble final supplemental evidence after all jobs have committed their outputs."""
from publish import *
def finish():
    pr=readtab('paired');p=readtab('performance');z=readtab('measurements');coverage=readtab('coverage')
    author=pr.query("metric=='panel' and baseline=='owen_complete_search'").set_index(cell).loc[cells].reset_index()
    rows=[];sota=[]
    for c in cells:
        r=scope(author,c).iloc[0];v=scope(p,c).query("method=='owen_complete_search'").iloc[0]
        rows.append([label(c),int(r.settings),f'{r.p6:.4f}',f'{r.other:.4f}',f'{r.lo:.4f}, {r.hi:.4f}',f'{v.worlds:,.0f}'])
        sota.append(dict(setting=label(c),links=r.links,settings=r.settings,P6=r.p6,Owen_search=r.other,difference=r.difference,CI_low=r.lo,CI_high=r.hi,worlds_Owen_search=v.worlds,decision=r.status))
    texrows('owen_rows',rows)
    display=pd.DataFrame(sota);display.to_csv(T/'extended_owen_comparison.csv',index=False)
    status={'Supported win':'lower error','Supported loss':'higher error','Inconclusive':'inconclusive'}
    summary='; '.join(label(c)+' '+status.get(scope(author,c).iloc[0].status,'descriptive') for c in cells)
    language={'Supported win':'lower P6 error','Supported loss':'lower Owen-guided error','Inconclusive':'inconclusive'}
    groups=[]
    for state,word in language.items():
        group=[label(c) for c in cells if scope(author,c).iloc[0].status==state]
        if group:groups.append(word+' on '+', '.join(group))
    (T/'owen_interpretation.tex').write_text('The paired fitting-panel comparisons yield '+('; '.join(groups))+'. This inference concerns the sampled author adaptation under the common feature game.\n')
    result=ROOT/'REPORT.md'
    with result.open('a') as f:f.write('\n## Supplemental author-Owen completion\n\nThe acquisition cap was extended after the primary analysis while keeping solver settings and every enrolled link fixed. The paired fitting-panel results below apply to that common feature game.\n\n'+md(display)+'\n')
    data=pd.read_csv(T/'baseline_serving.csv');ci=pd.read_csv(T/'primary_sensitivity.csv');signal=pd.read_csv(T/'signal_by_width.csv')
    with (ROOT/'COMPUTE_COST.md').open('a') as f:f.write('\n## Isolated baseline processes\n\nAt the smallest registered width, k=4, 16 methods per cell each served four scheduled queries in a dedicated process. Table [baseline_serving.csv](tables/baseline_serving.csv) reports actual first-query startup, warm online and amortized times, preparation and peak RSS. These timings are separate from the main multiworker experiment; the machine and filesystem can still be shared.\n')
    with (ROOT/'PREDICTOR_QUALITY.md').open('a') as f:f.write('\n## Functional input sensitivity\n\nExact singleton replacement against the fitting mean, averaged within the largest candidate pool. Thresholds are absolute logit units and used for description only. Every locked link remains enrolled.\n\n'+md(signal[signal.d.isin([1152,96])])+'\n')
    scope_tag=lambda c:label(c)
    wins=sum(author.status=='Supported win');losses=sum(author.status=='Supported loss');inc=sum(author.status=='Inconclusive')
    # Counts describe six prespecified cells, rather than pooling raw and derived logits.
    (T/'owen_slide.tex').write_text(f'The supplemental comparison extends the author adapter to {int(author.settings.sum()):,} paired settings. Across the four raw cells: '+', '.join(f'{i} {label_}' for i,label_ in [(sum(author[author.dataset!="uci"].status=="Supported win"),"supported P6 wins"),(sum(author[author.dataset!="uci"].status=="Inconclusive"),"inconclusive"),(sum(author[author.dataset!="uci"].status=="Supported loss"),"supported losses")])+'.\n')
    ex=json.loads((T/'enrollment_audit.json').read_text());errors=[]
    for file in T.glob('independent_*.json'):
        a=json.loads(file.read_text());errors.extend(a['errors']['keep']+a['errors']['remove'])
    counts={stage:len(list((ROOT/'runs'/stage).glob('*/completed.json'))) for stage in ['low','singleton','cost','expanded','high','completion']}
    audit=f"""# Final scientific and delivery audit

| Gate | Evidence and outcome |
| --- | --- |
| 0. Input provenance | Four JODIE original-model-input settings and two CollegeMsg derived representation settings. SNAP file inspected row by row; timestamps and the eight channel definitions are recorded. |
| 1. Predictor quality | All eight frozen snapshots passed the preregistered held-out AUROC and AP thresholds. Model hashes, logits, split cuts and training manifests are retained. UCI validation AP selected its checkpoints. |
| 2. Native intervention correctness | Sixteen development width/checkpoint numerical checks; six exhaustive 8-player Owen and greedy checks; 176 separate direct keep/remove checks on eight real examples. Maximum absolute example discrepancy {max(errors):.3g} logits. See the preserved initial Reddit TGN gradient failure and common corrected derivative. |
| 3. Baseline coverage | Full 24 links per cell for the lower-cost roster and exact singleton. Capped author Owen, its wrapper, one hierarchical permutation and both greedy directions were attempted across the whole grid. Higher-cap coverage is reported separately, including failed partial paths. |
| 4. Independent evaluation | Three frozen manifests reconstructed exactly. Distinct new link IDs verified against earlier releases. Twenty-four new targets per dataset, shared across architectures. Eight held-out donor vectors value-disjoint from all fitting vectors of this study on eligible channels. Four additional validation targets per dataset stayed outside confirmation. |
| 5. Cross-setting analysis | Separate four-cell raw table and two-cell derived table, with link-cluster intervals and six-block sensitivity. No global average of logit errors. Supplemental author completion was launched after the primary comparison and is exploratory. |
| 6. Publication | The editable report and deck, matching spoken script, callable, 20 vector figures, seven comparison tables, sources, measurements, manifests and archive checks are included. See the executed final-check log for the PDF page and numerical checks. |

## Numerical lineage

The current analysis checked {len(z):,} method/seed/query/width/budget records directly against their keep/remove arrays. The full P6 grid has {len(z[z.method=='P6']):,} settings from 72 distinct temporal targets. Directory counts are {counts}. The two-link pilot is excluded from the merged table. Completion at multiple capacities remains labeled by capacity. The frozen search source hash is `c061c60d3d6a9f33f332980ce1833ee4dbd59a603112c49cd4cc428a883a012d`. Earlier P6-B checksums and the preceding release checker passed. Published scripts use the same table rows as the report. The bootstrap sensitivity table also gives 98.75% pointwise intervals for the four primary raw settings.

## Limits that affect interpretation

- New explanation IDs are independent of method development. Histories overlap chronologically. One Wikipedia endpoint pair occurred in P2 under a different event ID; the present query was retained as enrolled. None of the 276 test-link pairs in any dataset share an enrolled candidate event, although unedited historical ancestors can still overlap.
- The archived QIEA weights lack complete source training logs. Their held-out metrics use this study's chronological split and negative protocol, which can differ from published predictor evaluations. A new explanation cohort does not demonstrate that historical training never accessed a target.
- Chronological 24-link structural enrollment requires twelve recent shared reachable events. The native computations can propagate through older history; this is not an exhaustive explanation of all events. Raw candidate width can change both event and coordinate coverage.
- Derived UCI channels are edited at model input with downstream representations held fixed. The UCI predictors and their links can support representation claims only. Single-checkpoint cells limit generalization to training seeds.
- The 2,048 acquisition cap can prohibit the first greedy step or a full attribution vector. Full-budget raw forward greedy completed on two locked links, and backward greedy has incomplete or absent target masks. The 32,768-world author completion retained 8/192 sampling; increasing the cap permits the intended estimate and does not make finite samples exact Owen values.
- P6 fitting gains do not guarantee reference transfer or suppression. Intervals are pointwise unless explicitly labeled otherwise. Secondary win/loss counts are exploratory.
- Runtime includes shared-machine contention. Cold-process clocks can reuse the filesystem cache. Example native parity is sampled; the full result ledger was checked arithmetically from native logits. IG quadrature and sampled Owen have measurable approximation error. Singletons and signed slope estimates use different definitions.
- Native reproduction requires the listed external JODIE arrays, raw predictor weights, prior native environment and vendor code. The recorded-data analysis needs none of those binaries. Training and software import paths are documented in REPRODUCE.md.
"""
    write('FINAL_AUDIT',audit)
    with (ROOT/'slides/speaker_script.md').open() as f:script=f.read()
    start='The comparable full-cohort supplemental result is'
    if start in script:script=script[:script.index('\n'+start)]+script[script.index('\n## 14.'):]; 
    insert=f'\n{start} recorded in the report for all six settings. On the four original-input settings, the paired comparison against Owen with search gives {sum(author[author.dataset!="uci"].status=="Supported win")} supported P6 wins and {sum(author[author.dataset!="uci"].status=="Supported loss")} supported P6 losses. The 8/192 solver uses fixed topology and time. This extension was run after we saw the primary comparison.\n'
    script=script.replace('\n## 14.',insert+'\n## 14.');(ROOT/'slides/speaker_script.md').write_text(script)
if __name__=='__main__':finish()
