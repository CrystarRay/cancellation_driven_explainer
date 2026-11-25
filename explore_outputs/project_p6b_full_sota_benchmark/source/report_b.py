"""Build reports from the completed rows. Flags incomplete comparators explicitly."""
from analyze_b import *
def tab(v,n=5):
    def field(x):
        if pd.isna(x):return '—'
        if isinstance(x,(np.floating,float)):return format(x,f'.{n}g')
        return str(x).replace('|','/')
    lines=[list(v.columns),['---']*len(v.columns),*([field(x) for x in row] for row in v.itertuples(index=False,name=None))]
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in lines)
def md(file,title,parts):
    (D/(file+'.md')).write_text('# '+title+'\n\n'+'\n\n'.join(parts)+'\n')
def main():
    p=pd.read_csv(T/'pooled.csv');z=pd.read_csv(T/'settings.csv');z=z[z.phase=='main'];pairs=pd.read_csv(T/'paired.csv',dtype={'width':str});pairs=pairs[pairs.width=='pooled']
    mat=pd.read_csv(T/'completion.csv');attempt=pd.read_csv(T/'attempts.csv');att=attempt[attempt.phase=='main']
    ex=pd.read_csv(T/'exact.csv');numer=pd.read_csv(T/'numerical.csv');igr=pd.read_csv(T/'ig_completeness.csv');mask=pd.read_csv(T/'mask.csv');soft=mask.groupby('dataset')[['soft','discrete_worst','discrete_mean','back','worlds']].mean().reset_index()
    qual=pd.concat([pd.read_csv(f) for f in T.glob('probes_*.csv')]);host=read(T/'original_shap.json');ck=read(D/'locks/models.json');fresh=pd.read_csv(T/'fresh_summary.csv')
    qualorder=pd.DataFrame(read(T/'author_exhaustive_orders.json'))
    clock=pd.concat([pd.read_csv(f) for f in [T/'isolated_clocks.csv',T/'extra_isolated_clocks.csv'] if f.exists()]);wr=pd.read_csv(T/'wrapper_increment.csv')
    def get(ds,m):return p[(p.dataset==ds)&(p.method==m)].iloc[0]
    def cmp(m,metric='panel'):return pairs[(pairs.method==m)&(pairs.metric==metric)].copy()
    def small(m):
        v=cmp(m);return '. '.join(f'{r.dataset} {r.difference:+.5f} [{r.lo95:+.5f}, {r.hi95:+.5f}], {r.status.lower()}' for r in v.itertuples()) or 'No comparable outcomes.'
    def both(methods,metrics):
        return tab(p[p.method.isin(methods)][['dataset','method',*metrics,'settings']])
    def groups(metric,mode='min',track=None):
        res=[]
        for ds in ['wiki','reddit']:
            x=p[(p.dataset==ds)&(p.settings==(384 if ds=='wiki' else 128))]
            if track:x=x[x.method.isin(RANK if track=='A' else SEARCH)]
            v=x.loc[x[metric].idxmin() if mode=='min' else x[metric].idxmax()];res.append(f'{ds} {v.method} ({v[metric]:.5g})')
        return ', '.join(res)
    def methinfo(m):
        base=m.removeprefix('wrap_').removeprefix('panel_')
        if base.startswith('author'):
            return ('TGNNSHAP feature Owen','Original-host example reproduced','Author feature solver + common native valuation, outer '+('550 / inner 96' if '550' in base else '8 / inner 192'),'Exhaustive 8-cell control + stochastic convergence')
        if base.startswith('perm'):return ('Hierarchical permutation Owen','Independent approximation','Complete event-block permutations on common game','Exact 8-cell reference')
        if base=='kernel':return ('KernelSHAP','Pinned SHAP library','160 coalition samples on native flat game','Numerical endpoints, repeat seeds; no full-size exact oracle')
        if base in ['ig','ig64','midpoint','gradient','ablation']:
            return (base,'General-purpose method','Native original historical features','Endpoint/gradient or finite replacement checks')
        if base in ['forward','backward']:return ('Native '+base+' greedy','Direct objective baseline','Complete legal neighbors per step','Objective and hard cardinality checked on returned sets')
        if m in ['P6','P4','P2','ordinary','mask','IG3_exchange','signed_balance']:return (m,'Prior project implementation','Released native selection procedure','Release checks and native verification')
        return (m,'Sanity ranking','Seeded structural or random order','Identity and cardinality checks')
    lines=[]
    for ds in ['wiki','reddit']:
        vv=mat[mat.dataset==ds].copy()
        metadata=[methinfo(m) for m in vv.method]
        vv[['original','official_reproduction','native_adapter','exact_game_qualification']]=pd.DataFrame(metadata,index=vv.index)
        vv['reason']=np.where(vv.status=='FULL','Full paired coverage',np.where(vv.method=='backward','2048-world cap reached before target k',np.where(vv.method.str.contains('550'),'Registered four-link extension and 32768-world cap','Per-context forward cap')))
        save(ds+'_table_D',vv)
    mixture=p[p.method.str.contains('panel_')]
    md('REFERENCE_MIXTURE','Attribution under all three optimization references',[
        'Specified after the initial runs began, these exploratory estimators take the ordinary arithmetic mean of complete signed feature credits across the fitting mean and both empirical donors, before absolute ranking. All three acquisitions are charged. The gradient acquisition reuses the factual derivative. The search rule is identical to Track B. These comparisons test how the reference distribution available to the ranking affects retention and cost. The original primary test and its roster stay fixed.',
        tab(mixture[['dataset','method','panel','unseen','worlds','grad_rows','back','settings']]),
        '[Preserved sensitivity specification](locks/common_panel_sensitivity.md) · [Per-query outcomes](tables/settings.csv)'])
    comp=mat.pivot(index='method',columns='dataset',values='status').reset_index()
    md('BASELINE_COMPLETION_MATRIX','Table D · baseline coverage',[tab(comp),'FULL requires every registered seed, width and feature budget, giving 384 Wikipedia settings and 128 Reddit settings. A completed link count alone can mask missing budgets. The 550-order extension has a predetermined subset and reports all attempts. A missing subset has no inferred fidelity.', '[Wikipedia method/source/status matrix](tables/wiki_table_D.csv) · [Reddit matrix](tables/reddit_table_D.csv) · [Attempted resource expenditure](tables/attempts.csv)'])
    qa=qual[qual.method=='direction'].groupby(['dataset','d','state']).error.min().reset_index()
    md('NUMERICAL_VALIDATION','Numerical verification',[
        'G0 verified predictor hashes, frozen code and the existing P6 release. Fresh replay checked every returned distinct hard mask on 11 vectors and both interventions. Budget-specific methods sharing the same mask could reuse identical verification outcomes within a stage. Results exactly retain their registered indices and native event identity.',
        tab(numer[numer.phase=='main'].groupby('dataset').agg(contexts=('query','size'),max_archive_logit_difference=('max_archive_error','max'),min_withheld_to_fit_L2=('min_fit_distance','min')).reset_index()),
        'Central directional differences use three scales at factual and retained histories. Wikipedia uses 1e−3 to 1e−5 and Reddit 0.1 to 0.01 in unit-norm directions. Best absolute numerical discrepancies per case follow.',tab(qa),
        'Enumerating every outer order exposed a precision issue in the audit tolerance. Wikipedia maximum absolute error was '+f"{qualorder[qualorder.dataset=='wiki'].max_error.iloc[0]:.3g}"+' and Reddit was '+f"{qualorder[qualorder.dataset=='reddit'].max_error.iloc[0]:.3g}"+'. The initial audit applied a float64 threshold to the float32 check. The rerun applies the already registered Reddit native tolerance of 2e−5. No solver, score or enrollment changed. Both audit logs are preserved.',
        '[Cold native replay on new masks at all checkpoints](tables/cold_native.csv) · [Reference and replay checks per context](tables/numerical.csv) · [Released full-path finite differences](../project_p6_retained_state_search/tables/qualification.csv) · [Independent cold/batched replay](../project_p6_retained_state_search/tables/fresh_native.csv) · [Exact author check](tables/author_exhaustive_orders.json)'])
    ladder=qual[qual.method=='author'][['dataset','d','outer','inner','worlds','requests','complete','seconds']]
    author=att[att.method.isin(['author8','author550'])].groupby(['dataset','method','d']).agg(attempts=('query','size'),completed=('complete','sum'),total_worlds=('worlds','sum'),worker_seconds=('seconds','sum'),mean_worlds=('worlds','mean'),mean_seconds=('seconds','mean')).reset_index()
    recovery=[]
    for ds in ['wiki','reddit']:
        high=z[(z.dataset==ds)&(z.method=='author550')][KEY]
        for m in ['P6','author8','author550','wrap_author8','wrap_author550']:
            same=z[(z.dataset==ds)&(z.method==m)].merge(high,on=KEY)
            if len(same):recovery.append(dict(dataset=ds,method=m,links=same['query'].nunique(),settings=len(same),panel=same.panel.mean(),unseen=same.unseen.mean(),worlds=same.worlds.mean(),selection_s=same.selection_s.mean()))
    save('owen_recovery_paired',recovery)
    md('OWEN_QUALIFICATION','Owen solver qualification and resource recovery',[
        f'The supported official-host example returned {len(host["records"])} attribution records in {host["seconds"]:.1f} seconds including initialization. The full-cohort common-game adapter uses the original feature function with eight event orders per valuation and up to 192 inner kernel draws per event. Monte Carlo error affects credit even when the final selected mask receives exact replay.',
        tab(ex.groupby(['dataset','method','budget'])[['mae','max_error','efficiency']].mean().reset_index()),'MAE compares each signed raw credit with exhaustive Owen enumeration. Efficiency here is the absolute discrepancy between the sum of credits and the full-minus-empty logit, independent of wall time. The separate finite-path estimator telescopes per path. Enumerating all six event orders in the author solver is an audit-only control.',
        '## Development width ladder',tab(ladder),'## Original confirmation links',tab(author),
        'At width 576 the following methods were evaluated on the same four extension links per dataset. The matched subset is descriptive. At width 1,152 every 550/96 extension attempt exhausted the cap.',tab(pd.DataFrame(recovery)),
        'For any incomplete 550/96 acquisition the cap is 32,768 distinct native worlds. The solver spends that budget estimating conditional values for event orders and feature coalitions, with many requested worlds shared. Original author solver: not completed at this width under the stated resource limit for the attempts marked incomplete. Only complete credit vectors enter subset comparisons. The 8/192 adapter has its own measured status at both widths.',
        '[Exact numerical trials](tables/exact.csv) · [Group and player counts](tables/owen_dimensions.csv) · [Ranks across independent samples](tables/attribution_repeatability.csv) · [Path variability](tables/permutation_sampling_variance.csv) · [All budgets and timings](tables/attempts.csv)'])
    md('IG_QUALIFICATION','Integrated Gradients numerical convergence',[
        'The primary IG baseline integrates along the fitting-mean-to-factual straight line with 16 Gauss–Legendre points. One weighted derivative per interpolation point is charged. A prespecified comparison with higher quadrature on numerical qualification links motivated a supplemental full-cohort 64-node control. The acquired credit vector is stored before search. The completeness discrepancy is the absolute signed-sum error in logits.',
        tab(igr.groupby(['dataset','d']).agg(contexts=('query','size'),mean_error16=('residual16','mean'),max_error16=('residual16','max'),mean_error64=('residual64','mean'),max_error64=('residual64','max'),mean_credit_L1_change=('l1_change','mean')).reset_index()),
        'A small completeness error constrains the sum of the credit vector. Coordinates can still have integration error or move in rank. A large error qualifies the accuracy of a given 16-node attribution; the independent replay of its selected subset remains a measured model outcome.', '[Full endpoint diagnostics](tables/ig_completeness.csv) · [Supplemental protocol](locks/ig_sensitivity.md) · [Convergence figure](figures/09.pdf)'])
    md('SINGLETON_ABLATION','Exact singleton ranking and guided search',[
        'At each context, all d eligible factual coordinates were individually set to their fitting-mean values with complete native propagation. The signed finite replacement effects are stored at full width. The marginal effect on the factual history and the effect of retaining a feature alone are different quantities. Equal fitting and factual values still receive an exact evaluated credit.',
        both(['ablation','wrap_ablation','P6'],['panel','unseen','worlds','back','online_s']),
        'Acquiring the complete rank costs 576 or 1,152 native worlds, before common search and verification. The benchmark physically reuses the acquisition across k and charges each standalone comparison the full amount. [Finite-difference credit agreement](tables/credit_checks.csv) · [Cost against width](figures/10.pdf)'])
    greedy=att[att.direction.isin(['forward','backward'])].groupby(['dataset','direction','d']).agg(contexts=('query','size'),min_reached_size=('size','min'),max_reached_size=('size','max'),total_worlds=('worlds','sum'),worker_seconds=('seconds','sum'),mean_worlds=('worlds','mean'),mean_seconds=('seconds','mean')).reset_index()
    md('GREEDY_SEARCH','Complete-neighborhood greedy search',[
        'Forward selection starts empty. At each step it considers every unselected coordinate and measures the three-reference objective for all distinct candidate worlds. Backward selection starts full and evaluates all one-coordinate deletions. Ties follow native eligible-coordinate order. Any cardinality that was never reached produces no metric. The respective caps are 65,536 and 2,048 unique evaluations per context; an unaffordable next step is skipped in full.',tab(greedy),
        both(['forward','P6'],['panel','unseen','suppression','worlds','online_s']), '[Complete and partial coverage](tables/completion.csv) · [Greedy timing by target k](figures/11.pdf)'])
    md('MASK_OPTIMIZATION','Projected differentiable historical mask',[
        'The archived P2 D_mask takes three projected updates with a continuous cardinality constraint. It uses raw historical inputs, the optimization panel and a worst-panel surrogate. The final top-k has exactly k coordinates. Independent hard-mask replay defines the reported method performance. Relaxed error and hard worst-panel error use the same unit.',tab(soft),
        'Paired P6 minus discrete mask panel errors and exploratory 95% intervals. '+small('mask'), '[All soft and discrete cases](tables/mask.csv) · [Frozen implementation](../project_p2_multibranch/source/search.py)'])
    md('ATTRIBUTION_RANKING_RESULTS','Track A · historical feature credit rankings',[
        'Each row ranks the magnitude of a native fitting-mean credit, or uses its declared structural ordering. The outcome is the native three-reference retained-logit error of the selected top-k. The exact-game diagnostic addresses Owen attribution accuracy separately. Lowest complete-coverage mean panel error within Track A: '+groups('panel',track='A')+'.',
        both(['gradient','midpoint','ig','ig64','ablation','kernel','author8','perm4','random_top','recency','structural'],['panel','unseen','suppression','worlds','online_s']),
        '[Wikipedia Table A by width and k](tables/wiki_table_A.csv) · [Reddit Table A](tables/reddit_table_A.csv) · [Seed stability](tables/seed_stability.csv) · [Width stability](tables/width_stability.csv)'])
    md('OBJECTIVE_MATCHED_SEARCH','Track B · sparse subset selection',[
        'Every common wrapper uses the same BASE policy, charged factual derivative, native targets, two rounds and up to two measured proposals per round. The initial ranking changes across wrappers. The later exchange surrogate uses the fitting-panel gradients. The separately labeled perm_guided also replaces proposal slopes with three-reference permutation estimates.',
        both(['P6','P2','P4','ordinary','wrap_gradient','wrap_midpoint','wrap_ig','wrap_ig64','wrap_ablation','wrap_author8','perm_guided','forward','mask'],['panel','unseen','suppression','worlds','back','online_s']),
        'Paired change produced by adding common search to the same credit vector, in panel-error logits.',tab(wr[(wr.metric=='panel')&wr.wrapped.isin(['wrap_author8','wrap_ig','wrap_gradient','wrap_ablation'])][['dataset','wrapped','difference','lo','hi']]),
        '[Wikipedia Table B](tables/wiki_table_B.csv) · [Reddit Table B](tables/reddit_table_B.csv) · [Wrapper effects including cost and transfer](tables/wrapper_increment.csv)'])
    for col,file,title in [('panel','IN_PANEL_FIDELITY','Three fitting-reference retention errors'),('unseen','UNSEEN_REFERENCE_FIDELITY','Withheld-reference fidelity'),('suppression','COMPREHENSIVENESS','Native predicted-class suppression')]:
        metrics={'panel':['panel','worst'],'unseen':['unseen','tail','out_worst','out_var','gap'],'suppression':['suppression','absolute']}[col]
        desc={'panel':'Absolute retained-logit discrepancy is averaged within the panel. Each original link has equal weight within a complete dataset comparison.','unseen':'Eight withheld value-disjoint vectors are evaluated after the mask is fixed. Tail loss averages the two largest errors, and the transfer gap is unseen mean minus fitting-panel mean.','suppression':'The factual logit orients the target before selection. Positive values weaken the factual predicted class. Absolute output movement is shown separately. Both metrics here average the three fitting-reference removal histories.'}[col]
        md(file,title,[desc,both(['P6','P2','P4','ordinary','wrap_author8','forward','ig','ablation','mask'],metrics),'Paired P6 differences and query-cluster intervals are recorded for every comparator. [Exploratory and primary intervals](tables/paired.csv) · [All native outcomes](runs/main)'])
    costs=['worlds','grad_rows','back','verify_worlds','selection_s','verify_s','warm_s','online_s','total_s']
    md('COMPUTE_COST','Compute accounting',[
        'A logical selection world is one input evaluated through native execution, including a differentiated input. Backward calls and differentiated rows are separate counters. Every verified mask requires 22 logical worlds. A cold context also obtains the factual native logit, one shared factual world, and Wikipedia checks an additional independent factual readout. A cached context can reuse that work. The selection caps exclude factual preparation and final verification, each reported separately. Shared computation is available equally. Acquisition is charged once per standalone explanation. Timing of archived P6/P2/P4 and gradient/IG rankings was remeasured and parity-checked on the same contexts. Structural ranking times include the seeded ordering. IG3 exchange retains its archived selection timing.',
        both(['P6','P2','P4','gradient','ig','wrap_ig','author8','wrap_author8','ablation','forward'],costs),
        'Warm service = selection + amortized on-stage verification. Online service also includes measured game setup. The standalone total adds historical census construction, shared bank build and full prefix construction charged to one request. Shared one-time preparation measurements come from the qualified P5 infrastructure. Wikipedia prefix caches use 121,412,864 bytes per seed. Actual fresh-process first response with prebuilt disk cache is a separately timed endpoint; concurrent system load and filesystem caches affect these times. Process high-water memory is an upper bound shared by work executed in that worker.',
        tab(clock[clock['repeat']==0][['dataset','method','d','k','process_to_first_s','select_s','verify_s','peak_kib']],4),
        '[Per-setting breakdown](tables/settings.csv) · [Primary process clocks](tables/isolated_clocks.csv) · [Further process clocks](tables/extra_isolated_clocks.csv) · [Earlier measured shared build](../project_p5_large_scale_feature_benchmark/tables/shared_cost.json)'])
    fronts={ds:pd.read_csv(T/f'{ds}_table_C.csv') for ds in ['wiki','reddit']}
    md('FIDELITY_COST_FRONTIER','Fidelity and compute frontiers',[
        'Nondominance uses three measured coordinates per dataset and track: mean fitting-panel loss, mean withheld-reference loss and total service cost. Every comparison includes the complete common cohort. Frontiers change with the choice of cost measure. Points on a frontier need not be best on its individual endpoints.',
        tab(pd.concat([a[a.frontier_rank==1] for a in fronts.values()])[['dataset','track','method','panel','unseen','total_s','worlds','grad_rows','back']]),
        '[Wikipedia Table C](tables/wiki_table_C.csv) · [Reddit Table C](tables/reddit_table_C.csv) · [Online two-dimensional frontier](figures/17.pdf)'])
    regs=pd.read_csv(T/'regimes.csv')
    same=[]
    for ds in ['wiki','reddit']:
        pp=z[(z.dataset==ds)&(z.method=='P6')]
        for m in ['ordinary','P2','P4','wrap_gradient','wrap_ig','wrap_author8','ig','gradient']:
            mm=z[(z.dataset==ds)&(z.method==m)];jj=pp.merge(mm,on=KEY,suffixes=('_p','_b'))
            for mode,mask_ in [('worlds',jj.worlds_p==jj.worlds_b),('worlds_and_backward',(jj.worlds_p==jj.worlds_b)&(jj.back_p==jj.back_b)),('worlds_backward_and_rows',(jj.worlds_p==jj.worlds_b)&(jj.back_p==jj.back_b)&(jj.grad_rows_p==jj.grad_rows_b))]:
                v=jj[mask_];same.append(dict(dataset=ds,method=m,match=mode,settings=len(v),panel_delta=(v.panel_p-v.panel_b).mean()))
    save('realized_equal_cost',same)
    md('MATCHED_COST_RESULTS','Table C · actual cost and cap eligibility',[
        'The resource ladder asks which complete, fixed algorithms fit a ceiling. It does not truncate acquired attribution vectors to satisfy low caps. 16 native forward worlds cannot buy frozen P6 selection. The 32-world ceiling admits P6, P2 on eligible settings, ordinary exchange and several derivative baselines. Actual differentiated inputs and latency still differ. Unlimited accuracy comparisons appear in a separately labeled extended regime.',
        tab(regs[(regs.ceiling.astype(str)=='32')&regs.method.isin(['P6','P2','P4','ordinary','wrap_gradient','wrap_ig','wrap_author8','mask'])][['dataset','method','status','settings','worlds','grad_rows','back','panel','online_s']]),
        'Equality of all three compute counters can leave zero matched rows. Common ceiling and common wrapper comparisons support narrower resource claims. [Realized equal-count intersections](tables/realized_equal_cost.csv) · [All ceilings, widths and feature sizes](tables/regimes_by_width_budget.csv) · [Wikipedia](tables/wiki_table_C.csv) · [Reddit](tables/reddit_table_C.csv)'])
    co=cmp('wrap_author8')
    md('STATISTICAL_COMPARISONS','Paired inference on historical target links',[
        'The primary comparator and endpoint were named before baseline acquisition. Repeated checkpoints, feature budgets, widths and donors stay inside the link. Twelve thousand paired link-bootstrap draws give the mean-difference intervals. Adjacent groups of four chronological links provide a sensitivity analysis with only four blocks per dataset. Shared graph histories limit population inference. The study also requires the observed difference to reach 0.001 logit in magnitude.',
        'An additional exploratory sign-flip analysis controls familywise error across the 15 prespecified panel comparators per dataset using Holm adjustment. It assumes approximately symmetric link effects and cannot eliminate dependence from shared graph histories. [Familywise sensitivity](tables/secondary_holm.csv)',
        tab(co[['dataset','links','difference','median','win_pct','lo95','hi95','lo975','hi975','block_lo','block_hi','relative_to_logit','status']]),
        'The primary pair uses the 97.5% interval for the two dataset tests. Other method, width, latency and metric comparisons have nominal exploratory 95% coverage. A win count across related methods does not supply an additional independent test. The held-out donor and training-panel outcomes estimate distinct intervention games. [All paired results](tables/paired.csv) · [Cohort IDs](locks/cohorts.json)'])
    counts=[]
    for ds in ['wiki','reddit']:
        vv=pairs[(pairs.dataset==ds)&(pairs.metric=='panel')&pairs.method.isin(ROSTER)]
        counts.append(dict(dataset=ds,registered=len(ROSTER),supported_wins=(vv.status=='Supported win').sum(),supported_losses=(vv.status=='Supported loss').sum(),other_or_incomplete=len(ROSTER)-(vv.status.isin(['Supported win','Supported loss'])).sum()))
    counts=pd.DataFrame(counts);save('majority',counts)
    md('P6_WIN_LOSS_MATRIX','Table E · direction and uncertainty',[
        'The matrix reports P6 minus each baseline. Lower is favorable for retention and time; higher is favorable for signed suppression. Supported secondary directions use nominal paired intervals and the registered practical threshold. Incomplete panels are flagged even if their completed cases appear favorable. The table below counts the 15 registered panel comparisons per dataset.',tab(counts),
        tab(pairs[(pairs.metric=='panel')&pairs.method.isin(ROSTER)].pivot(index='method',columns='dataset',values='status').reset_index()),
        '[Wikipedia Table E including incomplete methods](tables/wiki_table_E.csv) · [Reddit Table E](tables/reddit_table_E.csv)'])
    md('FAILURE_ANALYSIS','Limits and failure cases',[
        'The structural pool covers the enrolled original inputs; inferences apply to replacing eligible raw coordinates against these donor values. Retaining a prediction can exploit cancellation, and a sufficient subset can give weak signed suppression. Eight withheld donors characterize a limited empirical reference distribution. Differences between Wikipedia and Reddit also change architecture and logit scale.',
        'Fitting-panel gains cannot be transferred to other reference values by assumption. P6 minus P2 unseen differences: '+ '; '.join(f'{r.dataset} {r.difference:+.5f} [{r.lo95:+.5f}, {r.hi95:+.5f}]' for r in cmp('P2','unseen').itertuples())+'.',
        'Backward greedy exhausted its budget before the target cardinalities. The 550/96 setting increases event-order sampling and lowers inner feature sampling compared with 8/192. Its successful results cannot be read as exact wide-game Owen credits. KernelSHAP at 160 samples and hundreds of players can encounter a singular regression; the pinned library used its least-squares fallback. Signed credit and ranking stability are empirical at these budgets. The 8/192 author result has a known sampling budget, and its high-dimensional attribution error has no exact full-width oracle. Reference-bank and prefix preparation times are shared historical measurements; process high-water RSS does not isolate a single tensor allocation.',
        '[Links where P6 loses on transfer](figures/19.pdf) · [Sampling sensitivity](tables/attribution_repeatability.csv) · [Full per-link records](tables/settings.csv)'])
    md('INDEPENDENT_CONFIRMATION','Separate prospective link check',[
        'The 512-setting principal study completes baselines retrospectively on known P6 confirmation links. A separate prospective check enrolled four additional links per dataset, one per chronological window, with prior target pairs excluded. It holds out donor values, uses d=1,152, all four feature budgets, one seed per dataset and independent native verification. Each dataset therefore contributes four link clusters to these measurements. These observations were excluded from retrospective intervals.',
        tab(fresh[['dataset','method','links','settings','panel','unseen','suppression','worlds','back']]),'[Paired linkwise prospective differences](tables/prospective_paired.csv) · [Prospective IDs](locks/fresh.json) · [New donor references](locks/fresh_refs.json) · [Prospective native outputs](runs/fresh)'])
    direct=[('P2','P2'),('P4','P4'),('full gradient ranking','gradient'),('midpoint gradient ranking','midpoint'),('IG16 ranking','ig'),('IG16 plus search','wrap_ig'),('adapted author Owen ranking','author8'),('adapted author Owen plus search','wrap_author8'),('exact singleton ranking','ablation'),('native forward greedy','forward')]
    answers=[f'**{i}. P6 versus {n}.** {small(m)}.' for i,(n,m) in enumerate(direct,1)]
    cold_first=clock[clock['repeat']==0]
    cold_winners=', '.join(f'{ds} {v.loc[v.process_to_first_s.idxmin(),"method"]} ({v.process_to_first_s.min():.2f} s)' for ds,v in cold_first.groupby('dataset'))
    answers+=['**11. Differentiable masks.** Three projected updates followed by hard top-k had higher native panel error than P6 on both datasets. Hardening raised average worst-panel error on Wikipedia (0.19716 to 0.21229) and reduced it on Reddit (0.83720 to 0.75766). '+small('mask')+'. See the paired relaxed and discrete outcomes in MASK_OPTIMIZATION.md.',
              '**12. Lowest panel error.** '+groups('panel')+'.','**13. Lowest unseen mean error.** '+groups('unseen')+'.','**14. Highest signed suppression.** '+groups('suppression','max')+'.',
              '**15. Lowest latency.** Lowest full-cohort mean online service time was '+groups('online_s')+'. The lowest observed cold first-response times at d=576 and k=4 were '+cold_winners+'. These are one-case measurements on a shared machine.',
              '**16. Frontier methods.** '+'. '.join(ds+' selection track: '+', '.join(a[(a.track=='B')&(a.frontier_rank==1)].method) for ds,a in fronts.items())+'.',
              '**17. Large width.** '+ '; '.join(f'{r.dataset} P6 {r.p6:.5f}, author + search {r.baseline:.5f}, difference {r.difference:+.5f} [{r.lo95:+.5f}, {r.hi95:+.5f}]' for r in pd.read_csv(T/'paired.csv').query('method=="wrap_author8" and metric=="panel"').itertuples() if str(r.width)=='1152')+'.',
              '**18. Extra information and budget.** P6 spends 18 selection worlds and one reverse call across three differentiated references. The common ranking wrappers spend their full acquisition plus the identical search procedure. The 32-world bracket includes strong ordinary searches. Equality of forward counts alone does not establish equal derivative work, and this study cannot isolate all internal algorithmic causes.',
              '**19. Full Owen cost.** The measured 8/192 adapter costs '+', '.join(f'{ds} {get(ds,"author8").worlds:,.0f} native worlds and {get(ds,"author8").selection_s:.1f} selection seconds on average' for ds in ['wiki','reddit'])+'. The 550/96 per-context attempt cap was 32,768. Unfinished runs give a lower bound on required work.',
              '**20. Published-method comparability.** The supported host example reproduces the original API. Exact-game and common-protocol results compare a pinned author-solver adaptation with frozen structural/time inputs. The independent permutation estimator and common search wrapper carry separate labels.',
              '**21. Supported advantages.** P6 reduced in-panel error and total service cost relative to the registered author-guided search on both datasets. It also reduced in-panel error versus P2, P4, gradient-guided, IG-guided and singleton-guided search. On Wikipedia, P6 had lower unseen error than forward greedy. The separate paired tables quantify uncertainty for these secondary endpoints.',
              '**22. Supported disadvantages.** '+'. '.join(ds+' unseen losses against '+(', '.join(pairs[(pairs.dataset==ds)&(pairs.metric=='unseen')&(pairs.status=='Supported loss')].method) or 'no complete comparator at the chosen threshold') for ds in ['wiki','reddit'])+'. On Reddit, P6 also had lower predicted-class suppression than P2 and the principal author-guided search comparator.',
              '**23. Majority.** '+'. '.join(f'{r.dataset}: {r.supported_wins} of {r.registered} registered panel comparisons support P6 at the specified rule' for r in counts.itertuples())+'. These exploratory pair counts weight related methods equally.',
              '**24. Class-project contribution.** The project demonstrates original-coordinate explanations, fair attribution-plus-search controls, execution through two native temporal architectures, and exact intervention verification. The retrospective and prospective evidence supports presenting scoped performance and reference tradeoffs.',
              '**25. Main limitation.** Strong fitting-panel retention can coexist with poor transfer to other plausible donor values. Full-width Owen has sampling uncertainty, and the original protocol has 16 dependent chronological links per dataset. Additional independent graph histories and donor distributions would most directly test external validity.']
    links='[Three-reference credit sensitivity](REFERENCE_MIXTURE.md) · [Ranking-only results](ATTRIBUTION_RANKING_RESULTS.md) · [Objective-matched search](OBJECTIVE_MATCHED_SEARCH.md) · [Supported wins and losses](P6_WIN_LOSS_MATRIX.md) · [Fidelity–cost frontier](FIDELITY_COST_FRONTIER.md) · [Prospective check](INDEPENDENT_CONFIRMATION.md) · [Reproduction](REPRODUCE.md)'
    md('REPORT','P6-B · full-scale historical feature explanation benchmark',[
        'This retrospective paired study evaluates the frozen explainer on 16 Wikipedia links at three checkpoints and 16 Reddit links at one checkpoint. Each uses both candidate widths and four feature budgets. All 512 registered P6 masks received fresh native keep/remove evaluation. The primary endpoint measures the mean fitting-panel retained-logit discrepancy. Lower error means that the selected historical features better preserve the factual prediction.',
        '**P6 had the lowest observed mean in-panel error among full-coverage methods on Wikipedia. Exact forward greedy was more faithful on Reddit, at much higher cost.** On both datasets P6 used 18 selection worlds and won the registered comparison against adapted author-Owen plus search. On Reddit, P2 generalized better to withheld references. These results support a class presentation about low-budget prediction preservation and its transfer limits.',
        '## Registered result',tab(co[['dataset','p6','baseline','difference','lo975','hi975','block_lo','block_hi','win_pct','status']]),
        'The comparator uses the author feature-Owen function at 8 outer samples and 192 inner samples plus the same objective-matched subset search used for gradient, IG and singleton credits. This comparison evaluates the sparse-selection task and its stated compute regimes. It does not establish a universal attribution leaderboard. Exact greedy supplies a higher-compute control, and eight withheld donors independently test transfer to replacement values.',
        both(['P6','P2','P4','wrap_author8','wrap_ig','wrap_ablation','forward'],['panel','unseen','suppression','worlds','grad_rows','back','online_s']),
        links,'## Answers to the 25 research questions',*answers])
if __name__=='__main__':main()
