from analyze import *
def read(s):return pd.read_csv(ROOT/f'tables/{s}.csv')
def cat(pat):return pd.concat([pd.read_csv(p) for p in sorted((ROOT/'tables').glob(pat))],ignore_index=True)
def md(t,cols=None):
    if cols is not None:t=t[cols]
    fmt=lambda x:f'{x:.6g}' if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(t.columns)+' |','|'+'---|'*len(t.columns)]+['| '+' | '.join(map(fmt,row))+' |' for row in t.itertuples(index=False,name=None)])
def doc(file,title,body):(ROOT/f'{file}.md').write_text('# '+title+'\n\n'+body.strip()+'\n')
def report():
    dev=read('development');comb=read('combination');prune=read('pruning');tests=read('test_summary');pair=read('paired_intervals');allm=read('all_metrics');probes=read('probes')
    matched=cat('matched_*.csv');summary=[]
    for ds,z in matched.groupby('dataset'):
        for m in ['p2_in_gain','p2_out_gain']:
            a=z.groupby('query')[m].mean();lo,hi=interval(a);summary.append(dict(dataset=ds,endpoint=m,mean=a.mean(),median=a.median(),low=lo,high=hi))
    mm=pd.DataFrame(summary);table('matched_intervals',mm)
    num=read('numerics');live=cat('live_*.csv');perf=cat('throughput_*.csv');depth=read('test_depths');ce=read('continuous_discrete');iq=cat('pairs_*.csv')
    tested=tests[tests.method=='final']
    def branch(prefix,extra):
        return md(dev[dev.method.str.startswith(prefix+'_')|dev.method.isin(extra)],['method','dataset','out','inside','feas','worlds','seconds'])
    head='Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.\n\n'
    doc('BRANCH_A_BALANCED','A · Balanced subset selection',head+branch('A',['project_p','P_fixed40'])+"""

Each candidate costs three keep and three removal worlds. The constraint uses the least favorable signed class suppression. A_suppression maximizes that quantity. A_weight subtracts it from retained error only as a development comparison. A_pareto adds the suppression-extreme exchange as a second proposal, then applies the floor rule to verified incumbents. The evolving nondominated archive is reconstructed from the same measured proposals. The 40-world retention-only control spends the same logical budget on more masks.

Constraining removal increased floor attainment on both graphs and materially degraded worst-panel retention. Weak removal can be a real limitation when the user wants evidence whose removal suppresses the predicted class. Balanced search did not earn a place in the final retention solver. No claim of simultaneous improvement is supported. [Nondominated masks after each probe](tables/candidate_pareto.csv)""")
    doc('BRANCH_B_REFERENCES','B · Generalization across replacement patterns',head+branch('B',['project_p'])+"""

All comparisons were evaluated against the same three registered in-panel references, including methods optimized on a different subset. B_average accepts candidates by mean panel discrepancy. B_mean uses only the fitting mean. B_conditional chooses empirical donors close to the event rows on ineligible raw coordinates. B_diverse uses farthest-first coverage. B_hard screens donors using absolute predicted all-replaced contrast. B_random5 evaluates two additional random empirical references. B_proxy uses a tail linear sensitivity estimate over 25 fitting vectors for proposal screening. Proxy optimization improved Reddit unseen error but had excessive common-panel error. B_challenger limited the proxy to the second near-tied proposal. The less complex B_average won the registered tournament.

Separate tradeoffs are visible in the table. Optimizing on one reference was cheap but damaged the common-panel result. Draws are value-disjoint on each query, with a changed empirical distribution arising from deduplication. The common-panel score does not certify performance for arbitrary histories or donor distributions.""")
    doc('BRANCH_C_ADAPTIVE','C · Spending native evaluations on exchanges',head+branch('C',['project_p','refresh','P_fixed40'])+"""

C_diverse requires alternatives with distinct added and removed addresses. C_conditional recalculates slopes only when the signed surrogate residual disagrees substantially with the native incumbent. In C_three the third pair of probes extends the measured trajectory. Unconditional refresh is retained as a direct competitor. Conditional refresh improved common-panel error in development, with more reverse evaluations. The later combination stage tested its value specifically alongside the average-reference incumbent. A matched-call confirmation control found a Reddit unseen benefit and a Wikipedia in-panel loss. [Paired equal-call measurements](tables/matched_intervals.csv)""")
    doc('BRANCH_D_MASKS','D · Continuous masks, rounding and discrete repair',head+branch('D',['project_p','gradient'])+"""

Each step projects the continuous mask onto the capped simplex with sum k. The solver differentiates three native retained worlds, follows the worst-reference slope and projects after each step. At the end it takes exactly the top k coordinates and measures the hard mask. Three continuous steps fit the branch budget. The hybrid supplies the hard set and a magnitude incumbent to one exchange round.

"""+md(ce[ce.phase=='dev'].groupby(['dataset','method'])[['relaxed','rounded']].mean().reset_index())+"""

The hybrid's discrete measurement includes its later verified exchanges. Both initializers and two separate mask random seeds at k=8 are preserved. Rounding sometimes helped and sometimes hurt; weak optimization under the limited budget also matters. The experiments do not establish that all differentiable mask solvers fail. [Direct rounding by optimizer seed](tables/maskround_wiki.csv)""")
    doc('BRANCH_E_INTERACTIONS','E · Finite interaction census and group exchanges',head+branch('E',['project_p'])+"""

Each development link supplied nine within-event pairs and nine cross-event pairs selected by original position. For each pair the measured quantity is singleton A plus singleton B minus joint removal. Mean absolute within/cross interactions were 0.0000171/0.00000112 on Wikipedia and 0.000158/0.000136 on Reddit. No tested pair exceeded 0.001/0.003 logits, far below the registered 20% material-pair gate. The double-swap method tests exact joint groups proposed by additive slopes; the randomized double swap controls for an increased move size. We stopped before fitting an interaction model. A rare interaction elsewhere remains possible. [Raw individual and joint effects](tables/pairs_wiki.csv)""")
    doc('BRANCH_F_EFFICIENCY','F · Reuse, batching and allocation',head+branch('F',['project_p','P_fixed40'])+"""

Batching identical development worlds gave 2.80× Wikipedia and 3.36× Reddit serial-to-batched speed ratios; maximum deviations were 1.25e−14 and 2.39e−6 logits. The chronological Wikipedia prefix bank is inherited from H1 and shared across methods. Compact and independently mutable native evaluations agreed on each development query. A query-local early stop saved more worlds on Wikipedia. In a separate, fixed-total-budget workload diagnostic, initial measured residuals assigned one, two or three rounds across links. It used the same number of worlds as two rounds per link. The pool scheduler requires a batch of queries, so it was not incorporated into the single-query API.

"""+md(cat('allocation_*.csv').groupby(['dataset','mode'])[['worlds','worst','out_mean']].mean().reset_index())+"""

Six actual chronological explanations served consecutively, including all setup and verification, gave the following timings. The cold-start process reused existing disk prefix banks; warm-repeat also reused in-memory model, graph index and context caches. Both passes returned identical sets.

"""+md(perf))
    doc('BRANCH_TOURNAMENT','G1 · Development tournament',head+md(read('tournament').sort_values('relative_unseen'))+"""

The screen requires floor-attainment rate within 10 percentage points of Project P and limits the increase in common-panel worst retention. Among eligible variants B_average had the best relative unseen-error score, weighting both datasets equally. Each development graph contributes five links. This comparison selected one complete solver before the later combination and pruning cohorts were read. The unconstrained per-query solver qualified as a *population operating point* under these screens; it does not guarantee the floor on every example.""")
    doc('COMPONENT_COMBINATION','G2 · Controlled component addition',head+md(comb)+"""

The registered order added stopping first, then tested conditional refresh. Stopping saved measured worlds within the quality tolerances. Adding refresh to that candidate passed the joint development rule for a relative unseen gain. The table includes the starting method, each component alone on the baseline, either addition to the winner, and their combination. Six targets across two datasets are enough for this bounded selection decision but weak evidence of a general component interaction. The full candidate was average-panel measured exchange with stopping and conditional refresh.""")
    ptab=probes[(probes.phase=='prune')&(probes.method=='full')].groupby(['dataset','stage','kind']).agg(evaluated=('accepted','size'),became_incumbent=('accepted','sum'),final_unique_mask=('final','sum')).reset_index()
    table('proposal_yields',ptab)
    doc('PRUNING_RESULTS','G3 · Backward elimination',head+md(prune)+"""

Removal order and acceptance decisions:

"""+md(pd.DataFrame([{k:v for k,v in a.items() if k!='metrics'} for a in load('locks/elimination.json')]))+"""

Every tested removal failed a quality, floor or cost condition. For example removing refresh raised Reddit worst-panel error from 0.0328 to 0.0388. Removing stopping increased measured worlds. Replacing the signed-descent initialization or eliminating feedback also failed. Therefore post-combination pruning saved **zero native worlds and zero algorithm components**; the full and frozen choices have identical masks, fidelity, memory use and time. Earlier tournament elimination excluded mask gradients, double swaps, adaptive donor banks and explicit removal probes. Their exclusion should not be counted again as a pruning saving. Identical configuration aliases shared computations and native verification deduplicated identical sets.

"""+md(ptab)+"""

Within each solver run proposals are unique. The final-mask column records which probe supplied the final incumbent; uniqueness among probes does not quantify a counterfactual benefit if that proposal family were removed. The no-alternate, one-round, no-feedback and one-reference re-evaluations address the latter question.""")
    doc('SUFFICIENCY_RESULTS','Independent retention fidelity',md(read('test_by_k').query("method=='final'"),['dataset','k','in_mean','in_worst','out_mean','out_worst','tail90'])+"""

All four cardinalities were included in the registered endpoint. Costs and errors vary materially by target. The fitted panel consists of three replacements; tail90 over eight unseen draws is descriptive. Full selection results include every control. [All seed, method and query outcomes](tables/all_metrics.csv)""")
    doc('COMPREHENSIVENESS_RESULTS','Signed predicted-class suppression',md(tests[tests.method.isin(['final','project_p','refresh','gradient','owen','ig','s4','ablation'])],['dataset','method','suppression','minsup','absolute','signed_logit','feasible'])+"""

Mean signed class suppression, minimum signed class suppression, and mean absolute removal measure different things. Mean suppression was positive for P2 on both graphs, while minimum suppression averaged negative. Factual class sign is applied independently to each target. A floor can be negative; satisfying it allows a limited increase in the predicted-class logit. Both methods met the registered floors only about half the time on confirmation. Direct constrained search in Branch A improved the fraction of qualifying cases at a cost in retention. The callable explicitly reports the floor and whether it was met.""")
    doc('REFERENCE_GENERALIZATION','Value-disjoint donor validation',md(tested,['dataset','in_mean','in_worst','out_mean','out_worst','tail90','degradation_ratio'])+"""

Out-of-panel mean error was about 20.3× mean in-panel error on Wikipedia and 4.20× on Reddit. These are ratios of aggregated means and avoid unstable divisions by near-zero individual errors. Nearest fit-to-withheld Euclidean distances at eligible addresses were strictly positive in every query. Minimum confirmation distances were 0.03760 Wikipedia and 0.51973 Reddit. A replacement-vector ID alone would have missed the duplicate-value problem in Project P. [All reference IDs, intervention magnitudes and distances](tables/reference_distances.csv)

The Wikipedia target with highest mean unseen error was 145201: P2 had mean in-panel error 0.000594 and unseen error 0.479794. All such cases remain in the primary means. On Reddit, query 668310 had corresponding errors 0.02789 and 0.11031. Reference robustness beyond the registered distribution remains unresolved.""")
    doc('SOTA_COMPARISON','Frozen-predictor comparisons',md(tests,['dataset','method','in_worst','out_mean','out_worst','suppression','feasible','selection_worlds','backwards','seconds'])+"""

The author TGNNSHAP feature-Owen routine uses fixed-time event groups and the native raw-coordinate valuation. The adapter from Project P was exercised on three donors with 96 inner and up to 550 outer samples. It explains marginal allocation in its game. Owen_search uses three separately computed credit vectors to optimize the same group-selection task. IG uses 16 Gauss–Legendre nodes. Both gradient variants and exact observed-background singleton removal rank absolute fitting-mean credit. S4 optimizes absolute removal. The fixed-k mask and the search controls receive the same three-donor pool. The 40-world fixed control extends the worst-error search; the 22-world trunk may differ from Project P when fallback initializers coincide. The full candidate and final candidate are identical by pruning decision.

A supplementary post-freeze control receives exactly the frozen solver’s number of stages, native worlds and backward calls per query and k. It uses original worst-panel selection and spends its allowed refreshes first. This control receives extra schedule information but never sees withheld logits. Main results were frozen before this diagnostic. Positive gains favor P2.

"""+md(mm)+"""

This is an adapted historical-feature benchmark across two frozen predictors. It does not reproduce the original papers’ aggregate metrics or establish a universal SOTA ordering. [Original Project P code audit](../sota_feature_explainer_research/SOTA_REPRODUCTION.md)""")
    doc('FIDELITY_COST_FRONTIER','Operating points under competing objectives',md(read('pareto').query('k==0'),['dataset','method','nondominated','dominators'])+"""

A method dominates only if no worse in common-panel worst error, unseen mean error, minimum suppression and measured warm time, and strictly better on at least one. P2 is nondominated in both aggregate sets. Timing variation and the dimensionality of this frontier make nondominance a modest claim. Owen-guided search or unconditional refresh can produce stronger in-panel masks, and simple feature rankings often transfer better to unseen donors. Equal world count also does not imply equal derivative or CPU cost. [Frontiers by k](tables/pareto.csv)""")
    doc('COMPUTE_COST','Logical, physical and end-to-end computation',md(tested,['dataset','selection_worlds','backwards','differentiated','verification_worlds','seconds','verify_s','total_warm','rss_kib'])+"""

An unrefreshed full search uses one factual gradient world, three baseline worlds and up to six masks times three references, totaling 22. Each refresh adds three differentiated worlds in a single batched reverse call. Two refreshes give a maximum of 28. Early stopping returns the best measured incumbent. All methods are independently verified with eleven keep and eleven remove worlds. Identical selected sets across budgets and comparators were verified once physically and receive the same logical verification charge. Published-solver cache counts record actual uncached native worlds. Native gradient calls include their forward evaluation. Include verification when calculating serving latency. Method-level warm verification timing is amortized common-batch time; single-output serving latencies are measured separately.

The three archived Wikipedia prefix banks consumed 121,412,864 bytes each, with 12.49 seconds total original construction time. Earlier bank preparation was reused by every method. No new model fitting or training was run. The 160 historical rows used for query-specific reference construction, the 25-value fit bank and the associated indexing are included in setup. Fresh-process workload throughput and high-water RSS follow. RSS includes the model, library imports, raw data and allocator caches. It is not a per-method incremental allocation. Benchmark workers ran concurrently on CPU, one Torch/BLAS thread per worker, so small wall-time differences should be interpreted cautiously.

"""+md(perf)+"""

[Native forward, derivative and four-step mask pilot](tables/pilot_cost.csv) · [Live per-query timings](tables/live_wiki.csv) · [Per-method costs](tables/test_summary.csv)""")
    doc('INDEPENDENT_CONFIRMATION','G4 · Fresh targets and paired uncertainty',md(read('test_by_seed').query("method=='final'"),['dataset','seed','in_worst','out_mean','out_worst','suppression','feasible','selection_worlds'])+"""

There were 18 distinct later Wikipedia target links across seeds 11, 29 and 47, and 14 later Reddit links with the fixed TGAT. Queries were distinct from Project P’s registered development and confirmation targets. Each supplied 72 eligible coordinates, three historical events, four k values and eight evaluation donor patterns disjoint in value from all fitting patterns. Eighteen Wikipedia donors were direct-only, 18 mixed and 18 recurrent-only; observed maximum path depths reached 20 and minimum depths of recurrent-only donors reached 18. Reddit has temporal attention but no recurrent GRU memory. Both datasets use one temporal graph. Seed and k repetitions are dependent.

Whole-target percentile bootstrap intervals use 10,000 draws, keeping all seeds, budgets and replacements together. The coarser interval resamples adjacent chronological target pairs. Gains for error are competitor minus final. Gains for feasibility and signed suppression are final minus competitor. Positive values favor P2. These intervals describe conditional target sampling within the observed graphs and do not establish population variation across graph datasets.

"""+md(pair[(pair.comparator=='project_p')&pair.metric.isin(['in_worst','out_mean','out_worst','minsup','feasible'])],['dataset','metric','n','gain','median','low','high','block_low','block_high','wins','losses','ties'])+"""

The balanced primary endpoint failed on both datasets under the prespecified absolute margins and uncertainty rule. The alternative unseen-reference endpoint passed on Reddit against Project P and did not pass on Wikipedia. This distinction was retained after the equal-call diagnostic. [All pairwise contrasts](tables/paired_intervals.csv)""")
    doc('NUMERICAL_VALIDATION','Qualification and independent replay',md(num[num.phase=='test'].groupby('dataset')[['factual_error','fd_error','min_ref_separation']].agg({'factual_error':'max','fd_error':'max','min_ref_separation':'min'}).reset_index())+"""

Each query context was replayed at the observed values. A random directional derivative was checked through the original historical rows with epsilon 1e−5 on float64 Wikipedia and 0.01 on native float32 Reddit. Exact cold Wikipedia replay starts at empty memory, restores native 200-event commits and recomputes the affected suffix. Independent Reddit verification mutates original edge rows in the unmodified host and restores them after scoring. Both returned masks and their complementary removals were independently re-evaluated on first, middle and last held-out links per available seed. The largest errors follow. [All live witnesses](tables/live_wiki.csv)

"""+md(live.groupby('dataset')[['keep_error','remove_error']].max().reset_index())+"""

The post-freeze small Owen qualification enumerates 64 native worlds for three historical event groups of two coordinates. Exact credits distribute each legal outer-event and inner-feature order. Across eight query/checkpoint games the mean coordinate MAE was 1.03e−6 logits and the largest game-level MAE was 7.24e−6. Pinned author-solver errors are archived individually; sampling deviations are not singleton-effect errors. The integer binary-coalition diagnostic in the legacy Oracle uses fixed-width integers, so no uniqueness claim relies on that counter for 72 coordinates. The actual native cache keys use the full feature-row bytes. All categorical decisions use actual address tuples. [Sampled versus exact six-cell credits](tables/owen_small_wiki_11.json)

A development controller initially compared pandas series with different dataset index ordering. Explicit alignment repaired the decision routine before the pruning lock. A supplemental API validation import initially resolved to the S4 module. Giving the public P2 module a distinct name fixed it; selection code, cohorts, outcomes and thresholds were unchanged.""")
if __name__=='__main__':report()
