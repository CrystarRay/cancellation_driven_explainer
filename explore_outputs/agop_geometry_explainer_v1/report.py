import json
import platform
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from core import HERE,PARENT,SEED,STOPS,GEOMETRY_METHODS,write,sha,verify

ORDER=['memexplainer_native','mean_direction','mean_random_average','mean_residual',
       'agop8','agop_full_span','target_gradient','recency']
LABEL={'memexplainer_native':'Native MemExplainer','mean_direction':'Mean direction',
       'mean_random_average':'Mean + random (4 seeds)','mean_residual':'Mean + AGOP residual',
       'agop8':'Block AGOP top8','agop_full_span':'Block AGOP full span',
       'target_gradient':'Unprojected target gradient','recency':'Recency'}
ZH={'memexplainer_native':'原版 MemExplainer','mean_direction':'平均方向投影',
    'mean_random_average':'平均 + 随机7方向（4种子均值）','mean_residual':'平均 + AGOP额外7方向',
    'agop8':'每节点 AGOP 前8方向','agop_full_span':'每节点 AGOP 全经验空间',
    'target_gradient':'不投影的当前查询梯度','recency':'Recency'}
METRICS=['probability_difference','kl','logit_difference','surrogate_logit_error','target_gradient_capture']


def table(frame,digits=5):
    out=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    for values in frame.itertuples(index=False,name=None):
        out.append('| '+' | '.join(f'{x:.{digits}f}' if isinstance(x,(float,np.floating)) else str(x) for x in values)+' |')
    return '\n'.join(out)


def main():
    verify('SOURCE_LOCK.json');verify('FIT_SOURCE_LOCK.json');verify('SELECTION_LOCK.json')
    raw=pd.read_csv(HERE/'full_table.csv',dtype={'case':str})
    assert len(raw)==6600 and raw.case.nunique()==60
    random_mask=raw.method.str.startswith('mean_random_')
    keys=['case','stop','source','protocol','budget','candidate_count','retained_count','retained_fraction']
    random=raw[random_mask].groupby(keys,as_index=False)[METRICS].mean()
    assert raw[random_mask].groupby(['case','protocol','budget']).size().eq(4).all()
    random['method']='mean_random_average'
    percase=pd.concat([raw.loc[~random_mask,keys+['method']+METRICS],random],ignore_index=True)
    percase.to_csv(HERE/'per_case_table.csv',index=False)
    aggregate=percase.groupby(['protocol','method','budget'])[METRICS].mean().reset_index()
    aggregate.to_csv(HERE/'aggregate_table.csv',index=False)
    by_time=percase.groupby(['stop','protocol','method','budget'])[METRICS].mean().reset_index()
    by_time.to_csv(HERE/'by_time_table.csv',index=False)
    paired=[];rng=np.random.default_rng(SEED)
    case_order=percase[['case','stop']].drop_duplicates().sort_values(['stop','case'])
    ids=case_order.case.tolist();stops=case_order.stop.to_numpy()
    boot=np.concatenate([rng.choice(np.flatnonzero(stops==stop),(5000,20)) for stop in STOPS],axis=1)
    for protocol in ['strict','official_memory_only']:
        for budget in range(1,6):
            subset=percase[(percase.protocol==protocol)&(percase.budget==budget)]
            for metric in ['probability_difference','kl','logit_difference']:
                pivot=subset.pivot(index='case',columns='method',values=metric).loc[ids]
                for other in ['mean_direction','mean_random_average','target_gradient','memexplainer_native','agop8','agop_full_span']:
                    delta=(pivot.mean_residual-pivot[other]).to_numpy()
                    interval=np.quantile(delta[boot].mean(axis=1),[.025,.975])
                    paired.append({'protocol':protocol,'budget':budget,'metric':metric,'method':'mean_residual',
                        'control':other,'mean_difference':delta.mean(),'median_difference':np.median(delta),
                        'wins':int(np.sum(delta < -1e-12)),'ties':int(np.sum(np.abs(delta)<=1e-12)),
                        'losses':int(np.sum(delta>1e-12)),'descriptive_ci_low':interval[0],'descriptive_ci_high':interval[1]})
    paired=pd.DataFrame(paired);paired.to_csv(HERE/'paired_comparisons.csv',index=False)
    # Gradient capture diagnostics are calculated before and independently of
    # selected-history outcomes. Endpoint/neighbor split is descriptive.
    geometry_rows=[];block_rows=[];effect_rows=[];selection_overlap=[]
    cases=[c for g in json.loads((HERE/'CASES.json').read_text())['groups'] for c in g['cases']]
    for case in cases:
        fit=np.load(HERE/'fits'/f"{case['id']}.npz")
        node_meta=json.loads((HERE/'geometry'/f"{case['id']}.json").read_text())
        chosen=json.loads((HERE/'selections'/f"{case['id']}.json").read_text())['methods']
        effect_rows.append({'case':case['id'],'stop':case['stop'],
            'absolute_candidate_base_offset':abs(float(fit['base_logit']-fit['original_logit'])),
            'direct_read_singleton_rms':float(np.sqrt(np.mean(fit['direct']**2))),
            'target_memory_singleton_rms':float(np.sqrt(np.mean((fit['response_target_gradient']-fit['direct'])**2))),
            'mean_residual_memory_singleton_rms':float(np.sqrt(np.mean((fit['response_mean_residual']-fit['direct'])**2)))})
        for other in ['mean_direction','target_gradient','agop8','agop_full_span','memexplainer_native']:
            for budget in range(1,6):
                left=set(chosen['mean_residual'][str(budget)]['events']);right=set(chosen[other][str(budget)]['events'])
                selection_overlap.append({'case':case['id'],'stop':case['stop'],'control':other,'budget':budget,
                    'same_events':left==right,'jaccard':len(left&right)/len(left|right)})
        for node in node_meta['nodes']:
            block_fit=np.load(HERE/'geometry'/f"{case['id']}.npz")[f"gradients_{node['node']}"]
            block_a=block_fit.T@block_fit/len(block_fit)
            block_mu=block_fit.mean(axis=0);block_u=block_mu/max(np.linalg.norm(block_mu),1e-300)
            block_p=np.eye(172)-np.outer(block_u,block_u)
            residual_eigenvalues=np.linalg.eigvalsh(block_p@block_a@block_p)
            threshold=max(node['spectrum'][0]*1e-10,1e-20)
            residual_rank=int(np.sum(residual_eigenvalues>threshold))
            block_rows.append({'case':case['id'],'stop':case['stop'],'node':node['node'],
                'role':'endpoint' if node['node'] in (case['source'],case['destination']) else 'neighbor',
                'empirical_rank':node['empirical_rank'],'mean_fallback':node['mean_fallback'],
                'positive_residual_rank':residual_rank,'nominal_residual_axes_below_threshold':max(0,7-residual_rank),
                'orthogonality_error':node['orthogonality_error']})
        for method in GEOMETRY_METHODS:
            for role,mask in [('all',np.ones(len(fit['rows']),dtype=bool)),
                ('endpoint',np.isin(fit['rows'],[case['source'],case['destination']])),
                ('neighbor',~np.isin(fit['rows'],[case['source'],case['destination']]))]:
                denominator=float(np.sum(fit['target_gradient'][mask]**2))
                numerator=float(np.sum(fit[f'gradient_{method}'][mask]**2))
                geometry_rows.append({'case':case['id'],'stop':case['stop'],'method':method,'role':role,
                    'gradient_energy':denominator,'capture':numerator/denominator if denominator>1e-30 else np.nan})
    geometry=pd.DataFrame(geometry_rows);geometry.to_csv(HERE/'geometry_capture.csv',index=False)
    blocks=pd.DataFrame(block_rows);blocks.to_csv(HERE/'geometry_blocks.csv',index=False)
    rank_diagnostic={'blocks':len(blocks),'rank_below8_blocks':int((blocks.empirical_rank<8).sum()),
        'residual_rank_below7_blocks':int((blocks.positive_residual_rank<7).sum()),
        'empirical_rank_counts':{str(k):int(v) for k,v in blocks.empirical_rank.value_counts().sort_index().items()},
        'residual_rank_counts':{str(k):int(v) for k,v in blocks.positive_residual_rank.value_counts().sort_index().items()},
        'mean_empirical_rank':float(blocks.empirical_rank.mean()),
        'meaning':'The fixed top8/top7 budgets include numerically null directions when rank is insufficient. These padded directions are not learned positive-energy modes. Full-span control excludes them. No method was refit after observing this.'}
    write(HERE/'RANK_DIAGNOSTIC.json',rank_diagnostic)
    pd.DataFrame(effect_rows).to_csv(HERE/'singleton_effect_scales.csv',index=False)
    pd.DataFrame(selection_overlap).to_csv(HERE/'selection_overlap.csv',index=False)
    surrogate=percase.groupby(['protocol','method','budget']).surrogate_logit_error.agg(['mean','median','max']).reset_index()
    surrogate.to_csv(HERE/'surrogate_error.csv',index=False)
    native=json.loads((HERE/'NATIVE_AUDIT.json').read_text())
    fitting=json.loads((HERE/'FIT_AUDIT.json').read_text())
    evaluation=json.loads((HERE/'EVALUATION_AUDIT.json').read_text())
    costs=json.loads((HERE/'COSTS.json').read_text())['cases']
    cost_summary={'native_shared_warmup_tracing_and_attribution_seconds':native['seconds'],
        'shared_delta_direct_target_gradient_and_qualification_seconds':sum(c['shared_measurement_seconds'] for c in costs),
        'partner_geometry_seconds':sum(c['partner_geometry_seconds'] for c in costs),
        'exact_selection_seconds':{m:sum(c['selection_seconds'].get(m,0.) for c in costs) for m in GEOMETRY_METHODS+['memexplainer_native']},
        'fit_run_seconds':fitting['seconds'],'evaluation_seconds':evaluation['seconds'],
        'note':'Shared computations and numerical qualification included; these are component timings, not equal-compute deployment latencies.'}
    write(HERE/'COST_SUMMARY.json',cost_summary)
    native_files=[json.loads(p.read_text()) for p in (HERE/'native').glob('*.json')]
    padding=[x['case']['id'] for x in native_files if abs(x['checks']['padding_contribution'])>1e-8]
    primary=paired[(paired.protocol=='strict')&(paired.budget==3)&(paired.metric=='probability_difference')]
    main_table=aggregate[(aggregate.protocol=='strict')&(aggregate.budget==3)].set_index('method').loc[ORDER]
    secondary=aggregate[(aggregate.protocol=='official_memory_only')&(aggregate.budget==3)].set_index('method').loc[ORDER]
    results={'cases':60,'timepoints':STOPS,'methods_with_seeds':11,'summary_methods':8,'raw_rows':len(raw),
        'candidate_min':int(raw.candidate_count.min()),'candidate_max':int(raw.candidate_count.max()),
        'candidate_mean':float(raw.groupby('case').candidate_count.first().mean()),
        'strict_keep3':main_table[METRICS].replace({np.nan:None}).to_dict(orient='index'),
        'official_memory_only_keep3':secondary[METRICS].replace({np.nan:None}).to_dict(orient='index'),
        'primary_paired':primary.to_dict(orient='records'),'padding_cases':padding,
        'geometry_blocks':len(blocks),'mean_fallback_blocks':int(blocks.mean_fallback.sum()),
        'rank_diagnostic':rank_diagnostic,
        'fd_passed':fitting['fd_passed'],'fd_total':fitting['fd_total'],'native_original_parity_cases':40,
        'native_original_contribution_max_error':max(x['event_contribution_max_error'] for x in native['original40_case_parity']),
        'successful_run_seconds':native['seconds']+fitting['seconds']+evaluation['seconds']}
    write(HERE/'RESULTS.json',results)

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    colors=plt.get_cmap('tab10').colors
    for ax,protocol,title in zip(axes,['strict','official_memory_only'],['Memory + neighbor removal','Memory replay; original neighbor reads']):
        for i,method in enumerate(ORDER):
            part=aggregate[(aggregate.protocol==protocol)&(aggregate.method==method)].sort_values('budget')
            ax.plot(part.budget,part.probability_difference,marker='o',label=LABEL[method],color=colors[i],
                    lw=2.5 if method=='mean_residual' else 1.5,alpha=.95)
        ax.set(title=title,xlabel='Retained events',ylabel='Mean absolute probability error (lower is better)',xticks=range(1,6))
        ax.grid(alpha=.15)
    axes[1].legend(fontsize=8,loc='best')
    fig.suptitle('Independent geometry explainer vs native MemExplainer: 60 new queries',fontsize=14)
    fig.savefig(HERE/'comparison.png',dpi=180);fig.savefig(HERE/'comparison.pdf');plt.close(fig)

    report=['# Geometry explainer versus native MemExplainer','',
      'Completed fixed comparison:60 new positive queries,3 history cutoffs,1 frozen original TGN checkpoint.',
      'All11 method/seed variants and both interventions retained; no selected-history outcome tuning.',
      'Mean+AGOP residual is the prespecified main candidate; random controls average four seeds per query.','']
    report.extend(['The main candidate has lower mean strict keep3 error than native MemExplainer, but its paired interval includes zero; it does not consistently improve the mean/random controls or unprojected target gradient. Official-memory-only keep3 favors MemExplainer in mean error. This is mixed evidence, not established geometry-driven superiority.','',
       f'Important transfer finding: {rank_diagnostic["rank_below8_blocks"]}/{len(blocks)} local fits have numerical rank below8; {rank_diagnostic["residual_rank_below7_blocks"]}/{len(blocks)} have fewer than7 positive residual modes. Fixed-budget padded axes are numerically null and cannot all be called learned sensitive directions. The full-span control excludes null axes.',''])
    for protocol,title in [('strict','Primary: remove memory history and neighbor reads'),
                            ('official_memory_only','Secondary: replay memory; retain original neighbor reads')]:
        values=aggregate[aggregate.protocol==protocol].pivot(index='method',columns='budget',values='probability_difference').loc[ORDER]
        values.index=[LABEL[m] for m in values.index];values.columns=[f'keep{k}' for k in values.columns]
        report.extend(['## '+title,'','Mean absolute probability error; lower is better.','',table(values.reset_index(names='Method'),6),''])
    primary_text=primary[['control','mean_difference','median_difference','wins','ties','losses','descriptive_ci_low','descriptive_ci_high']].copy()
    primary_text['control']=primary_text.control.map(LABEL)
    report.extend(['## Prespecified paired comparisons','',
       'Mean+AGOP residual minus control at strict keep3; negative differences favor geometry. Intervals are descriptive node/query bootstrap stratified by timepoint, not independent-training significance.','',
       table(primary_text,6),'','## Metrics and timepoint variation','',
       table(main_table[['probability_difference','kl','logit_difference']].rename(index=LABEL).reset_index(names='Method'),6),''])
    for stop in STOPS:
        values=by_time[(by_time.stop==stop)&(by_time.protocol=='strict')&(by_time.budget==3)].set_index('method').loc[ORDER]
        report.extend([f'Cutoff{stop}:20 distinct-source queries.','',table(values[['probability_difference','kl']].rename(index=LABEL).reset_index(names='Method'),6),''])
    capture=geometry.groupby(['method','role']).capture.mean().unstack().reindex(GEOMETRY_METHODS)
    report.extend(['## Geometry and surrogate diagnostics','',
      'Target-gradient energy retained at candidate-only memory. Nodewise bases are fitted using other partners; the current target pair is excluded. Each probe puts its fitted node at a link endpoint. Actual targets can read that node as a neighbor, so role transfer is an additional limitation. Endpoint/neighbor breakdown is descriptive. Role-specific normalized means use cases with positive role-gradient energy; undefined zero-energy fractions remain in the raw table.','',
      table(capture.reset_index(),4),'',
      'Subset selection uses a sum of singleton-removal deltas and direct-neighbor effects. These finite effects need not add. The full surrogate-versus-actual residual table is in surrogate_error.csv. Good local gradient capture alone cannot establish fidelity after large history removal.','',
      'Singleton direct-read/memory response scales and candidate-base offsets are in singleton_effect_scales.csv. Selection overlap is in selection_overlap.csv; probability ties need not imply identical event sets.','',
      table(surrogate[(surrogate.protocol=='strict')&(surrogate.budget==3)][['method','mean','median','max']],5),'',
      '## Definition of methods','',
      'For every read node, mean_direction projects the current target gradient onto the signed partner-mean axis. mean_residual adds seven eigenvectors of the mean-orthogonal AGOP. Random adds seven random orthogonal axes (four complete selection runs). agop8 retains the top8 local AGOP axes; agop_full_span retains every positive empirical axis, without eigenvalue weighting. target_gradient retains the unprojected target derivative. All gradient methods share exact singleton measurements and exact squared-surrogate subset search. These are blockwise spaces, not a dense cross-node AGOP. Native MemExplainer retains original attribution and KL selection.','',
      'This is a new bridge from the previous mechanism experiment, not an unchanged rerun of its95.17% result or the previous context-averaged AGOP explainer.','',
      'RANK_DIAGNOSTIC.json records the severe rank reduction under candidate-only conditioning. When a fit has rank below8, the nominal8D eigenspace contains arbitrary directions in a numerically null space. Consequently full empirical span can have fewer dimensions and need not contain the nominal8D projector. No rank-adaptive retuning was performed after outcomes; full-span was already a prespecified control.','',
      '## Qualification and execution','',
      f'Candidates:range{results["candidate_min"]}–{results["candidate_max"]}, mean{results["candidate_mean"]:.2f}; common support matched native attribution in60/60 cases.',
      f'Target-gradient two-step differences:{fitting["fd_passed"]}/{fitting["fd_total"]} passed. All60 base and60 singleton state comparisons have zero error. Solvers passed20 native-KL and40 squared-error exhaustive checks.',
      f'Complete native forward/state replay for{evaluation["distinct_native_histories"]} distinct selected histories;{len(raw)} finite result rows. All variants locked before evaluation.',
      f'Native contribution parity against40 completed original full-trace cases:max error{results["native_original_contribution_max_error"]:.3g}. Original source files and attribution rules unchanged.',
      f'Padding event0 had nonzero removed contributions in{len(padding)} cases:{padding}. All remain in the primary tables.',
      f'Memory-bounded successful native stage peak RSS{native["max_rss_gib"]:.2f}GiB; fit{fitting["max_rss_gib"]:.2f}GiB; evaluation{evaluation["max_rss_gib"]:.2f}GiB.',
      f'Successful-stage runtime:{results["successful_run_seconds"]:.1f}s. Component timing in COST_SUMMARY.json includes shared measurements and checks, not matched deployment compute.','',
      'The first native attempt exceeded the intended16GiB budget (observed70.84GiB) and was terminated. It completed40 cases, preserved in native_memory_attempt/. The replacement performs the same requested native LRP computations in chunks of16, skipping unused record materialization; its40-case parity is required. A subsequent import-name collision was fixed before any calculation; its log is preserved in bounded_import_attempt/. No scientific protocol or selected-history outcome was changed.','',
      '## Limits','',
      'One Wikipedia checkpoint, positive links only, three shared-graph timepoints. No multi-training-seed, multi-dataset, paper-reproduction or novelty claim. The earlier documented training instability remains a limitation. Geometry uses extra probe queries and is not compute-matched to MemExplainer. Full-history target versus candidate-only base, endpoint-to-neighbor transfer and additive finite-removal approximation are all explicit limits. Random seeds are not extra independent cases.','',
      'The complete6600-row full_table.csv retains every seed, event list, probability, KL, logit and surrogate prediction. per_case_table.csv averages only the four random variants for fair paired summaries. Raw fit and selection artifacts, protocol/locks and audits are included.'])
    (HERE/'REPORT.md').write_text('\n'.join(report)+'\n')

    chinese_table=pd.DataFrame({'方法':[ZH[m] for m in ORDER],
        '严格删除，保留3事件':[float(main_table.loc[m,'probability_difference']) for m in ORDER],
        '仅memory重放，保留3事件':[float(secondary.loc[m,'probability_difference']) for m in ORDER]})
    comparisons=primary.set_index('control')
    notes=[]
    for other in ['mean_direction','mean_random_average','target_gradient','memexplainer_native']:
        row=comparisons.loc[other]
        notes.append(f'- 对{ZH[other]}：均值差{row.mean_difference:+.6f}，{int(row.wins)}胜/{int(row.ties)}平/{int(row.losses)}负。负差值表示AGOP额外方向更好。')
    chinese=f'''# 完整实验结果：geometry能否改善独立事件解释？

已完成60个新查询、3个时间点、保留1–5个事件、两种删除协议。主候选是“平均方向+7个AGOP额外方向”；平均方向、四组随机方向、完整当前梯度和原版MemExplainer均为固定对照。全部11个方法/种子结果保留，共6600行。

结论：严格删除的主预算上有均值优势，但尚未证明geometry稳定改善事件解释。对平均方向、随机方向和MemExplainer的配对差值区间均跨0；保留原邻居读取的次评估中，MemExplainer的均值更好。不能将本轮写成已稳定超越原版方法。

## 主结果

下表为平均预测概率误差，越低越好。主评估为同时删除未选事件的memory历史和邻居读取；第二列评估保留原邻居索引，两种干预不能混为一项性能。

{table(chinese_table,6)}

严格删除、保留3事件时，“平均+AGOP额外方向”的配对比较：

{chr(10).join(notes)}

完整1–5预算表及按时间点拆分见REPORT.md、aggregate_table.csv、by_time_table.csv。不能只挑最有利的预算或时间点。

## 这次到底构造了什么？

先在每个相关节点的172维memory中，用64个其他伙伴查询拟合AGOP，排除本轮所有目标链接。然后把当前预测的梯度投影到平均方向、平均加7方向等空间，以预测事件移除造成的logit变化。各方法使用同样的单事件重放变化、邻居读取变化和精确子集搜索。

因此“平均方向”是当前查询梯度在平均轴上的投影，不是旧实验的mean(abs(gradient))，也不是直接把伙伴平均梯度当作目标梯度。8维是每个相关节点的预算；“全经验空间”保留该节点所有数值上非零的拟合方向，并非全图稠密AGOP的加权二次型。

MemExplainer保持原版topology attribution、memory backtracking和KL事件选择目标；用等价精确搜索替代MOSEK。AGOP不使用它的LRP贡献值。

## 如何解读

刚才95.17%的机制实验说明敏感方向存在；本轮检验这些方向能否经由具体近似变成好的事件选集。需要分别检查：是否改善平均/随机方向，是否接近未经投影的当前梯度，以及是否优于原版MemExplainer。局部方向覆盖率高不自动保证删除大量历史后预测保持得好。

当前桥接还有两个明确限制：伙伴拟合让每个节点作为链接端点，但实际查询可能把该节点作为邻居读取；单事件memory变化和邻居效应被相加，联合删除时不一定可加。报告保留了端点/邻居方向覆盖与近似预测误差，供解释正面或负面结果。尚不能凭这些相关诊断确定唯一原因。

另外发现了明显的秩退化：{len(blocks)}个节点拟合块中，{rank_diagnostic['rank_below8_blocks']}个有效秩不足8；{rank_diagnostic['residual_rank_below7_blocks']}个不足7个正能量残余方向。固定8维预算会包含数值零空间里的方向，不能把它们都称为学到的敏感方向。这里的“全经验空间”只保留正特征值方向，因此维数可能反而少于名义8维；两者并不总是包含关系。这也说明不能直接把之前完整历史下的95.17%覆盖套到候选历史条件下。原始结果保留，未看结果后改维数重跑。

## 验证与范围

普通梯度方向差分{fitting['fd_passed']}/{fitting['fd_total']}通过；60组完整候选和60组单事件重放与原生更新完全一致。全部{evaluation['distinct_native_histories']}个不同选集都通过完整原生模型更新评价。按需归因与40个原版全量归因案例逐事件对照，最大差异{results['native_original_contribution_max_error']:.3g}；60例候选支持全部一致。

首次归因运行超过内存预算后已停止，改为按需求分块计算同一原版归因，失败日志保留。成功运行的归因峰值内存{native['max_rss_gib']:.2f}GiB。该执行优化不改变归因规则。

结果限定一个Wikipedia TGN检查点、三个时间点和正链接查询。没有重新训练多个种子，也不是整篇论文复现。所有原始数据、方法定义、选集和完整表都在本目录；不宣称SOTA或已验证的新颖性。
'''
    (HERE/'INTERPRETATION.md').write_text(chinese)
    write(HERE/'RUN_RECORD.json',{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
        'platform':platform.platform(),'device':'cpu','threads':1,'dtype':'float64',
        'phases':['prepare','native_stage (terminated for memory)','native_bounded_stage (import failure)',
                  'native_bounded_stage (qualified)','fit','evaluate','report','audit'],
        'no_selected_history_outcome_tuning':True,'successful_timing':cost_summary})
    print(json.dumps({'strict_keep3':results['strict_keep3'],'primary_paired':results['primary_paired'],
                      'seconds':results['successful_run_seconds']},indent=2))


if __name__=='__main__':main()
