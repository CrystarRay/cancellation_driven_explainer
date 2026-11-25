"""Generate measured tables from preserved target-level results."""
from analysis_p import *
from state_p import node
def doc(name,title,s):
    (ROOT/(name+'.md')).write_text('# '+title+'\n\n'+s.strip()+'\n')
def md(df,columns=None):
    d=df if columns is None else df[columns]
    def fm(x):
        if isinstance(x,(float,np.floating)):return f'{x:.6g}'
        return str(x)
    return '\n'.join(['| '+' | '.join(d.columns)+' |','|'+'---|'*len(d.columns)]+['| '+' | '.join(map(fm,v))+' |' for v in d.itertuples(index=False,name=None)])
def files(p):return pd.concat([pd.read_csv(f) for f in sorted((ROOT/'tables').glob(p))],ignore_index=True)
def run():
    read=lambda s:pd.read_csv(ROOT/f'tables/{s}.csv')
    df=read('all_results');s=read('method_summary');paired=read('paired');n=files('numerical_*.csv');rn=read('reddit_numeric')
    fix=read('stability');credit=read('overlap');p=read('prefix');i=files('interaction_*.csv');r=files('path_*.csv');a=files('discovery_*.csv');sr=read('resampling');ig=read('ig_convergence');sc=files('scaling_*.csv');act=read('per_context')
    test=s[s.split=='test'].set_index('method');red=s[s.split=='reddit'].set_index('method')
    wt=df[(df.split=='test') & (df.method=='anchored')];rt=df[(df.split=='reddit') & (df.method=='anchored')]
    cols=['method','worst','unseen','removal','absolute','seconds','forwards','backwards']
    cc=['split','method','mean_gain','median_gain','low','high','wins','losses']
    names=['anchored','uncorrected','relinearize','static','greedy6','gradient_rank','owen_rank','owen_search','midpoint_search','backward_greedy']
    def comp(g):return md(g.reset_index().sort_values('worst'),cols)
    doc('SOTA_COMPARISON','Direct native benchmark',"""All values average equally over target links, frozen seeds and k. Worst is the primary worst-panel absolute retention error. Unseen is the fourth donor. Removal is signed logit suppression at the fitting mean. Absolute is its absolute magnitude. Seconds are measured warm proposal or ranking costs; verification is separate. Forwards counts logical model worlds including differentiated worlds. All comparisons share the same eligible historical coordinates. A ranking estimates its authors’ credit; the search variants explicitly optimize retention. See the cost ledger for batched timing conventions.

## Wikipedia TGN

"""+comp(test)+"""

## Reddit TGAT

"""+comp(red)+"""

## Paired effect sizes

Positive gain means lower error from the frozen measured-residual solver. Each bootstrap draw resamples target links with seeds and budgets attached. Wins and losses count aggregated target links. Intervals are descriptive percentile intervals, without a multiplicity correction. They do not estimate variation over unseen datasets or model training runs.

"""+md(paired[paired.split.isin(['test','reddit'])&paired.method.isin(names)],cc))
    doc('FAITHFULNESS_RESULTS','Retention, removal and signed attribution',"""One fixed set per target, seed and k was locked before the seven final verification worlds. Keeping and removing a feature group are separate operations. A negative signed removal means replacement increased the target logit.

"""+md(s[s.split.isin(['test','reddit'])&s.method.isin(['anchored','gradient_rank','owen_rank','owen_search','greedy6','s4'])],['split','method','worst','meanref','removal','absolute','probability','unseen'])+"""

The removal-oriented S4 comparator produced greater absolute removal on average. Retention optimization can exploit cancellation and weak signal. Signed estimates describe derivatives at the factual values. Among selected material singleton replacements (absolute change above 1e−7), direction agreed on 2110/2114 Wikipedia entries and 480/480 Reddit entries. These repeated coordinates across budgets are descriptive observations. Mean selected-coordinate signed-estimate absolute error was 0.000298 and 0.000857 logits respectively. No joint additivity assumption is needed for the reported final native masks.

## Feature budget

"""+md(read('per_k').query("method=='anchored' and split!='dev'"),['split','k','worst','meanref','absolute','unseen'])+"""

[Individual native results](tables/all_results.csv) · [Original addresses and exact singleton effects](tables/feature_selections.csv) · [Overlap with other selections](tables/overlap.csv)""")
    doc('METHOD_ABLATIONS','Does measured feedback contribute?',"""All three exchange variants share candidate addresses, cardinality, initial masks, native evaluation budget, downstream replay and model. Static search changes initialization and timing of proposals. Only uncorrected isolates the intercept update. Relinearize additionally differentiates the current retained mask once for each of three references in both refinement rounds.

"""+md(paired[paired.split.isin(['test','reddit'])&paired.method.isin(['uncorrected','relinearize','static','greedy6'])],cc)+"""

The intercept correction improved the primary endpoint on every aggregated Wikipedia and Reddit target relative to its removal. The more expensive derivative refresh achieved a lower mean error on Reddit. Its interval includes zero. No temporal-specific attribution component or learned interaction model is present to ablate.

## Verified incumbent loss versus model queries

"""+md(p.groupby(['split','masks']).worst.mean().reset_index())+"""

Every method has access to the historical replay graph. These experiments isolate optimization feedback. They cannot establish that the local search principle is unique to temporal networks.""")
    doc('FIDELITY_FAILURES','When credit ranking misses sufficient subsets',"""On four new development targets, enumerate every coalition of eight candidate cells (two historical events) and every size-four retained subset. Comparing exact Owen ranking with discrete optima avoids attributing differences to Monte Carlo error. Mean fitting-reference error by target follows.

"""+md(a[(a.ref==0)&a.method.isin(['owen','gradient','greedy_keep','exact_keep'])].groupby(['query','method']).keep.mean().unstack().reset_index())+"""

This is a goal mismatch when the original task is to allocate marginal credits. At 64 cells the direct sufficiency competitors also exhibit a measurable discrete optimization gap. Their sign-aware variants, continuous masks and hard-mask rankings were retained for confirmation. [Development cases](tables/per_query.csv) · [Problem decision](SELECTED_RESEARCH_PROBLEM.md)""")
    doc('INTERACTION_FAILURES','Observed-background and coalition-averaged interactions',"""For all 28 pairs in each eight-coordinate game, the interaction is the mixed second difference. Its observed-background value holds all other eligible features factual. The Shapley interaction averages it under weights 1/[(n−1) choose(n−2,|S|)]. The sampling diagnostic draws 16 backgrounds from those weights. Magnitudes below are averaged over four target links, three seeds and five references.

"""+md(i.groupby('scope')[['observed','shapley','sampled']].agg(lambda v:abs(v).mean()).reset_index())+"""

Between-event effects were small in this structural sample. The experiment cannot establish that large higher-order interactions are absent across the historical population. Full group measurements remain the reference for evaluating any selected subset. The earlier H1 multi-event replay and G0 synthetic planted interaction answer different questions. [Pair-level records](tables/interaction_11.csv)""")
    doc('TEMPORAL_PATHWAY_FAILURES','Native historical routes and coverage',"""The affected-row implementation reuses unchanged native prefix states and recomputes every reachable changed GRU update and both layers of temporal attention. The same raw event row is substituted at every use. A diagnostic holds direct readout edge changes or the memory displacement at zero in turn. This is a computational pathway intervention. Both routes yielded finite effects, with mean absolute changes of 0.002675 (direct) and 0.001585 (memory) on the eight-cell fitting-mean interventions. Their finite changes need not add exactly.

At enrollment, minimum selected depths by category were 0 direct, 1 short, 3 medium, 8 long and 0 mixed. Mixed donors also have a depth-1 memory route. Among the most recent 32 eligible per stratum, selection favors a lower-cost affected cone. Across targets, long-stratum eligibility ranged from 23,480 to 33,619 event occurrences per requested stratum. Only two donors entered each explanation. The selected cones had up to ten affected updates. History age and computational depth have different units. The family established the importance of full replay and supplied no evidence of a missing pathway in the authors’ methods. [Donor census](tables/donors.csv) · [Selected features by route](tables/selection_by_depth.csv)""")
    doc('STABILITY_FAILURES','Reference choice, stochastic solvers and factual perturbations',"""A reference change alters both the signed displacement and the evaluand. Mean Jaccard of fitting-mean gradient top-k sets versus the first/last empirical substitutions was 0.242/0.239 on development. The zero reference gave 0.480. A per-event nearest historical donor chosen using only the unmasked coordinates gave 0.240. This last diagnostic is a finite nearest-donor comparison, without a fitted conditional distribution. Moving factual eligible values 0.1%% toward the fitting mean preserved all tested gradient rankings (Jaccard 1.0).

For the author Owen adapter, a combined larger inner budget and two different sample streams on the four development queries (seed 11) gave mean top-eight overlap %.3f and mean absolute credit difference %.3g. The simultaneous budget and stream change limits attribution of the variation. Exact small games separately check numerical targets. Two initializations of a sigmoid mask averaged 0.00916 and 0.00835 after discretization. The frozen solver is deterministic. On Wikipedia a separately sourced fourth donor duplicated a registered empirical reference on eligible values for all links. Reddit had eight distinct fourth-reference tests. The measured fourth-reference discrepancy of %.5f on Reddit exceeds its in-panel %.5f.

[Reference overlap](tables/stability.csv) · [Reference identity checks](tables/reference_panel.csv) · [Predictor-seed subset overlap](tables/between_model_stability.csv)"""%(sr.overlap.mean(),sr.mae.mean(),rt.unseen.mean(),rt.worst.mean()))
    doc('SCALABILITY_FAILURES','Cost of width, donor count and recurrent context',"""Development timings use cached exact batched singleton interventions. At fixed two donors, 16/32/64 eligible cells took 0.0234/0.0380/0.0757 seconds. With total eligible width held at 24, increasing from one to two to three historical events took 0.0167/0.0215/0.0334 seconds on development seed 11. The latter also changes the affected update cone.

The developmental cached forward and backward costs, original mutable prefix timing, verification and author coalition model calls are reported separately. The data support saving repeated native model-world evaluations when solving a group-selection task. They do not identify a general wall-time speedup over a single gradient attribution or a global scaling law. History depth, chronology, source activity and graph overlap covary. [Fixed-width event scaling](tables/event_scaling.csv) · [Summary and warm costs](tables/method_summary.csv)""")
    doc('GENERALIZATION_FAILURES','Distribution and architecture checks',"""The existing G0 synthetic h10 recovery stress already favors singleton ablation (92.4% planted-pair recovery) over temporal Owen (70.8%) and local gradients (66.7%). This prior finding rejects a general claim that more elaborate ranking solves synthetic recovery. The primary method optimizes fixed-k, three-reference logit sufficiency. Synthetic semantic recovery is a separate objective and no additional synthetic win is claimed.

Wikipedia development spans 4 earlier targets. The later 12 targets are separated into three four-target chronological windows; seed and route variation are preserved. Reddit transfer tests a distinct dataset, float32 inference, frozen two-layer TGAT attention without recurrent memory and a single archived checkpoint. Absolute scores and logit scales differ. Activity cutoff is the earlier development median; grouped estimates in the context table can have very few targets. The shared gain against a same-cost portfolio replicated. Generalization to a fresh replacement on Reddit was weaker. [Per-seed results](tables/per_seed.csv) · [Chronology](tables/per_window.csv) · [Panel and activity](tables/per_context.csv)""")
    doc('INDEPENDENT_CONFIRMATION','Confirmation design and its limits',"""The locked algorithm was served to 12 later chronologically distinct Wikipedia target links across all three checkpoints, and eight later Reddit links on a second architecture. Each target supplied 64 original historical feature addresses and four feature budgets. The 144 Wikipedia target/seed/budget combinations and 32 Reddit combinations have effective target counts of 12 and 8. The structural selection excludes earlier target links and keeps actual native routes. The same graph history may contribute to many targets.

"""+md(read('per_seed').query("method=='anchored' and split!='dev'"),['split','seed','worst','unseen','absolute','seconds'])+"""

The main bootstrap resampled whole target links 10,000 times per comparison. As a sensitivity check, six adjacent Wikipedia target pairs and four adjacent Reddit pairs were used as coarser clusters. The paired 95% intervals for the gain over the greedy portfolio were [0.000165, 0.001431] and [0.00460, 0.01402]. Even these blocks can share history. Confidence intervals describe this workload and give no across-graph population guarantee.

The published approximation, expensive re-gradient solver and fixed-budget gradient search have different costs. The frozen primary threshold was an absolute improvement exceeding 0.001 logits plus a positive lower paired bound against the strongest direct matched-cost competitor. Wikipedia missed the magnitude criterion against the static solver and greedy portfolio. Reddit cleared it against both, but higher-cost alternatives and an unregistered donor narrow the claim. [Registered decision](locks/problem.json) · [All comparisons](tables/paired.csv)""")
    doc('NUMERICAL_VALIDATION','Numerical and replay verification',f"""All three frozen Wikipedia weight files passed SHA256 verification before benchmarking. Maximum factual parity error across 48 query–seed contexts was {n.factual.max():.3g}. Maximum absolute directional derivative residual was {n.fd_error.max():.3g} at epsilon 1e−5. Independent from-empty-prefix mutable interventions on one target per split and seed agreed within {n.mutable_residual.max():.3g}. The independent replayer also checks the returned k=8 masks for every confirmation target against the original mutable predictor. [Raw checks](tables/selected_native_11.csv)

Reddit native factual and edited outputs were compared against direct mutations of the author's raw edge embedding table at observed, fitting-mean and halfway empirical values on all eight queries. Maximum residual was {rn.edited.max():.3g}; float32 directional finite differences at epsilon 0.01 had maximum residual {rn.fd_error.max():.3g}. The first attempt inherited float64 defaults from the Wikipedia code. An explicit float32 cast of TGAT weights and zero timestamps restored native execution without parameter learning. The freeze manifest retains the original adapter hash; the runtime manifest records the change. No cohort, selector or endpoint changed. Two application examples per predictor family were also independently regenerated, matching recorded selections exactly. [API checks](tables/api_validation.csv)

IG uses 16-point Gauss–Legendre quadrature. Across seed-11 development cases the maximum 16/32-point coordinate difference was {ig.diff16_32.max():.3g}; maximum completeness discrepancies were {ig.completeness16.max():.3g} and {ig.completeness32.max():.3g}. No converged-IG claim is made on every query. Exact eight-coordinate games sum legal Owen credits to the endpoint contrast to 1e−8. Sampling error is separately recorded. [Manifest](locks/runtime_manifest.json) · [Native Reddit validation](tables/reddit_numeric.csv)""")
    doc('COMPUTE_COST','End-to-end costs and comparable model calls',"""Across the Wikipedia confirmation workload, selection took 48.5 ms on average for the frozen solver, with 14.9 ms for verification; the Reddit means were 30.3 and 9.3 ms. Warm greedy portfolio times were 46.3 and 26.6 ms before verification, using the same 22 worlds. The static six-probe solver took 50.6 and 33.0 ms. Thus the fidelity improvement is measured at equal logical model cost, with actual wall times reported rather than assumed identical.

One factual backward, three reference-only forwards, eighteen proposal forwards and seven independently verified worlds yield 29 world evaluations including verification, normally seven batched model calls. The factual readout during context construction is additional. Native exact greedy uses 3 sum_(i=0)^(k−1)(64−i) forward worlds. Backward elimination similarly scales with the number of remaining candidates. Seeds, methods and budgets share cached prefix states. Archived H1 prefix banks cost 121,412,864 bytes per seed and 12.49 s in total to build across three seeds. Both cheap gradients and the proposed method use them. No additional predictor training, fitted geometry or method-specific training cost was incurred.

Four live API executions, including setup, are below. The first link of each dataset includes initial loading; the second shares model/data caches. Host high-water RSS ran around 1.34 GiB for Wikipedia and 2.14 GiB for Reddit in benchmark processes. This includes the interpreter, checkpoint, raw features, imports and earlier methods in that process. It cannot identify a per-method allocation. All runs use CPU and one BLAS/Torch thread per worker, with independent seed workers concurrent.

"""+md(read('api_validation'))+"""

Timing conventions matter. Ranking times for IG, Owen, KernelSHAP, midpoint and ablation charge the three-reference attribution bundle even when only the fitting-mean ranking is used. One factual gradient supplies every reference directly. Native forward greedy’s recorded seconds and batched calls measure the jointly produced k=1…32 curve, with logical worlds corrected for each individual budget. Shared baselines and derivative arrays across k can be reused. Do not sum duplicated per-budget preprocessing to estimate the whole study or compare these bundle times as standalone single-reference latency. Feature selection and CPU preparation outside model calls are included in method seconds. Shared setup, final verification and new end-to-end API examples are separate. [All measured costs](tables/all_results.csv) · [Equal-width scaling](tables/event_scaling.csv)""")
if __name__=='__main__':run()
