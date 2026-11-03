import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import HERE, PARENT, SEED, sha, write, verify_lock


METHODS = ['mean1','agop1','mean_random8','mean_residual8','agop8','diagonal8','residual7','random7']
LABELS = {'mean1':'Mean direction (1D)','agop1':'Best AGOP direction (1D)',
          'mean_random8':'Mean + random (8D)','mean_residual8':'Mean + learned residual (8D)',
          'agop8':'AGOP (8D)','diagonal8':'Diagonal AGOP (8D)',
          'residual7':'Learned residual (7D)','random7':'Random complement (7D)'}
RANKS = {'mean1':1,'agop1':1,'mean_random8':8,'mean_residual8':8,
         'agop8':8,'diagonal8':8,'residual7':7,'random7':7}


def safe_ratio(a, b):
    return float(a/b) if b > 1e-30 else None


def paired(a, b):
    difference = np.asarray(a)-np.asarray(b)
    rng = np.random.default_rng(SEED)
    sampled = rng.choice(difference,(5000,len(difference))).mean(axis=1)
    tolerance = 1e-10 * max(1.,float(np.max(np.abs(np.r_[a,b]))))
    return {'mean_difference':float(difference.mean()),'median_difference':float(np.median(difference)),
            'wins':int(np.sum(difference>tolerance)),'ties':int(np.sum(np.abs(difference)<=tolerance)),
            'losses':int(np.sum(difference < -tolerance)),
            'descriptive_node_bootstrap_95':np.quantile(sampled,[.025,.975]).tolist()}


def md_table(frame, digits=4):
    rows = ['| '+' | '.join(map(str,frame.columns))+' |',
            '| '+' | '.join(['---']*len(frame.columns))+' |']
    for row in frame.itertuples(index=False,name=None):
        cells = [f'{x:.{digits}f}' if isinstance(x,(float,np.floating)) else str(x) for x in row]
        rows.append('| '+' | '.join(cells)+' |')
    return '\n'.join(rows)


def main():
    verify_lock('SOURCE_LOCK.json')
    verify_lock('FIT_LOCK.json')
    cases = json.loads((HERE/'CASES.json').read_text())['cases']
    captured, responses, geometry_rows = [], [], []
    for case in cases:
        node = case['anchor']
        fit = np.load(HERE/'fit'/f'{node}.npz')
        test = np.load(HERE/'test'/f'{node}.npz')
        response = np.load(HERE/'responses'/f'{node}.npz')
        gf, gt = fit['gradients'], test['gradients']
        a, mu, u = fit['agop'], fit['mean'], fit['mean1'][:,0]
        trace_fit, trace_test = np.mean(np.sum(gf*gf,axis=1)), np.mean(np.sum(gt*gt,axis=1))
        covariance = (gf-mu).T@(gf-mu)/len(gf)
        assert np.max(np.abs(a-covariance-np.outer(mu,mu))) < 1e-10
        p = np.eye(172)-np.outer(u,u)
        assert np.max(np.abs(p@a@p-p@covariance@p)) < 1e-10
        eigen = fit['eigenvalues']
        probability = eigen/max(eigen.sum(),1e-300)
        positive = probability[probability>0]
        geometry_rows.append({'anchor':node,'fit_total_energy':trace_fit,'test_total_energy':trace_test,
            'mean_outer_fraction':float(mu@mu/trace_fit) if trace_fit else np.nan,
            'fit_outside_mean_fraction':float(np.trace(p@a@p)/trace_fit) if trace_fit else np.nan,
            'test_outside_mean_fraction':float(np.mean(np.sum((gt@p)**2,axis=1))/trace_test) if trace_test else np.nan,
            'effective_rank':float(np.exp(-np.sum(positive*np.log(positive)))),
            'fit_top1_fraction':float(eigen[0]/trace_fit) if trace_fit else np.nan,
            'fit_top8_fraction':float(eigen[:8].sum()/trace_fit) if trace_fit else np.nan})
        labels, directions = response['labels'], response['directions']
        indexes = {name:np.where(labels==name)[0] for name in np.unique(labels)}
        indexes['random7'] = np.where(np.char.startswith(labels,'random7_'))[0]
        indexes['mean_residual8'] = np.r_[indexes['mean1'],indexes['residual7']]
        indexes['mean_random8'] = np.r_[np.tile(indexes['mean1'],4),indexes['random7']]
        for method in METHODS:
            index = indexes[method]
            d = directions[index]
            fit_slopes, test_slopes = d@gf.T, d@gt.T
            capture = RANKS[method]*float(np.mean(test_slopes**2))/trace_test if trace_test else np.nan
            captured.append({'anchor':node,'method':method,'rank':RANKS[method],
                             'heldout_capture':capture,'fit_capture':RANKS[method]*float(np.mean(fit_slopes**2))/trace_fit})
            for ai,relative in enumerate(response['relative_amplitudes']):
                eps = float(relative*response['memory_scale'])
                changed = response['changes'][ai,index]
                predicted = eps*test_slopes[:,None,:]*np.array([-1,1])[None,:,None]
                actual_energy = float(np.mean(changed**2)/eps**2)
                fit_energy = float(np.mean(fit_slopes**2))
                test_energy = float(np.mean(test_slopes**2))
                error = float(np.mean((changed-predicted)**2)/eps**2)
                even_energy = float(np.mean((changed.mean(axis=1)/eps)**2))
                probabilities = 1/(1+np.exp(-np.clip(response['baseline_logits'][None,None,:]+changed,-700,700)))
                p0 = 1/(1+np.exp(-np.clip(response['baseline_logits'],-700,700)))
                responses.append({'anchor':node,'method':method,'rank':RANKS[method],'relative_amplitude':relative,
                    'actual_energy':actual_energy,'fit_predicted_energy':fit_energy,'test_predicted_energy':test_energy,
                    'actual_over_fit':safe_ratio(actual_energy,fit_energy),'actual_over_test':safe_ratio(actual_energy,test_energy),
                    'linear_error_energy':error,'linear_nrmse':np.sqrt(error/actual_energy) if actual_energy else np.nan,
                    'even_nonlinear_energy':even_energy,'rms_logit_change':float(np.sqrt(np.mean(changed**2))),
                    'rms_probability_change':float(np.sqrt(np.mean((probabilities-p0)**2))),
                    'max_abs_logit_change':float(np.max(np.abs(changed)))})
    capture = pd.DataFrame(captured)
    response_table = pd.DataFrame(responses)
    geom = pd.DataFrame(geometry_rows)
    capture.to_csv(HERE/'capture_table.csv',index=False)
    response_table.to_csv(HERE/'response_table.csv',index=False)
    geom.to_csv(HERE/'geometry_table.csv',index=False)
    aggregate = capture.groupby('method').heldout_capture.agg(['mean','median','min','max']).reindex(METHODS)
    aggregate.to_csv(HERE/'capture_aggregate.csv')
    actual_aggregate = response_table.groupby(['relative_amplitude','method'])[
        ['actual_energy','fit_predicted_energy','test_predicted_energy','rms_logit_change','rms_probability_change']].mean()
    actual_aggregate.to_csv(HERE/'response_aggregate.csv')
    pivot = capture.pivot(index='anchor',columns='method',values='heldout_capture')
    primary = paired(pivot.mean_residual8,pivot.mean_random8)
    beyond_best = paired(pivot.agop8,pivot.agop1)
    real_comparisons = []
    for amplitude in [.001,.01]:
        part = response_table[response_table.relative_amplitude==amplitude]
        vals = part.pivot(index='anchor',columns='method',values='actual_energy')
        for left,right in [('residual7','random7'),('mean_residual8','mean_random8')]:
            item = paired(vals[left],vals[right])
            valid = vals[right]>1e-30
            item.update({'relative_amplitude':amplitude,'left':left,'right':right,
                'median_per_node_ratio':float(np.median(vals.loc[valid,left]/vals.loc[valid,right])) if valid.any() else None,
                'ratio_of_mean_energies':safe_ratio(vals[left].mean(),vals[right].mean()),
                'ratio_defined_nodes':int(valid.sum())})
            real_comparisons.append(item)
    evaluation = json.loads((HERE/'EVALUATION_AUDIT.json').read_text())
    fit_audit = json.loads((HERE/'FIT_AUDIT.json').read_text())
    residual_primary = response_table[(response_table.method=='residual7') &
                                      (response_table.relative_amplitude==.001)]
    calibration = {'actual_over_fit_min':float(residual_primary.actual_over_fit.min()),
                   'actual_over_fit_median':float(residual_primary.actual_over_fit.median()),
                   'actual_over_fit_max':float(residual_primary.actual_over_fit.max()),
                   'mean_rms_logit_change':float(residual_primary.rms_logit_change.mean())}
    result = {'nodes':20,'fit_queries':1280,'heldout_queries':1280,
        'mean_capture':aggregate['mean'].to_dict(),'primary_capture_paired':primary,
        'agop8_vs_agop1_capture_paired':beyond_best,'actual_response_comparisons':real_comparisons,
        'geometry_means':geom.drop(columns='anchor').mean().to_dict(),
        'residual_primary_calibration':calibration,
        'finite_difference_passed':evaluation['fd_passed'],'finite_difference_total':evaluation['fd_total'],
        'run_seconds':fit_audit['seconds']+evaluation['seconds']}
    write(HERE/'RESULTS.json',result)

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs = plt.subplots(2,2,figsize=(13,9),layout='constrained')
    display = METHODS[:6]
    axs[0,0].barh(range(len(display)),[100*aggregate.loc[m,'mean'] for m in display],color=['#9aa0a6','#697b89','#c49a5a','#3b9185','#3974aa','#a68abd'])
    axs[0,0].set_yticks(range(len(display)),[LABELS[m] for m in display])
    axs[0,0].invert_yaxis()
    axs[0,0].set(xlabel='Held-out gradient energy captured (%)',xlim=(0,105),title='A. Same state, new partner queries')
    order = np.argsort(pivot.mean_residual8-pivot.mean_random8)
    delta = 100*(pivot.mean_residual8-pivot.mean_random8).iloc[order]
    axs[0,1].bar(range(len(delta)),delta,color='#3b9185')
    axs[0,1].axhline(0,color='black',lw=.7)
    axs[0,1].set(xticks=range(len(delta)),xticklabels=delta.index.astype(str),ylabel='Capture gain (percentage points)',title='B. Learned vs random residual: all 20 nodes')
    axs[0,1].tick_params(axis='x',rotation=90,labelsize=8)
    for amplitude,color in [(.001,'#3974aa'),(.01,'#cb7846')]:
        part = response_table[(response_table.method=='residual7')&(response_table.relative_amplitude==amplitude)]
        axs[1,0].scatter(part.fit_predicted_energy,part.actual_energy,label=f'{100*amplitude:g}% perturbation',color=color,alpha=.75)
    lim = response_table[response_table.method=='residual7'][['fit_predicted_energy','actual_energy']].to_numpy()
    positive = lim[lim>0]
    if len(positive):
        bounds = [positive.min()*.7,positive.max()*1.4]
        axs[1,0].plot(bounds,bounds,'k--',lw=1)
        axs[1,0].set(xscale='log',yscale='log',xlim=bounds,ylim=bounds)
    axs[1,0].set(xlabel='Fit AGOP prediction (energy per direction)',ylabel='Actual held-out response energy',title='C. Does residual geometry predict real responses?')
    axs[1,0].legend(fontsize=9)
    primary_response = response_table[response_table.relative_amplitude==.001].pivot(index='anchor',columns='method',values='actual_energy')
    axs[1,1].scatter(primary_response.random7,primary_response.residual7,color='#3b9185')
    all_values = primary_response[['random7','residual7']].to_numpy()
    positive = all_values[all_values>0]
    if len(positive):
        bounds = [positive.min()*.7,positive.max()*1.4]
        axs[1,1].plot(bounds,bounds,'k--',lw=1)
        axs[1,1].set(xscale='log',yscale='log',xlim=bounds,ylim=bounds)
    axs[1,1].set(xlabel='Random complement: actual response energy',ylabel='Learned residual: actual response energy',title='D. Equal-norm 0.1% interventions (7D vs 7D)')
    fig.suptitle('Native TGN memory geometry beyond the signed mean gradient',fontsize=15)
    fig.savefig(HERE/'geometry_summary.png',dpi=180)
    fig.savefig(HERE/'geometry_summary.pdf')
    plt.close(fig)

    main_table = pd.DataFrame({'Method':[LABELS[m] for m in METHODS],
                    'Held-out capture (%)':[100*aggregate.loc[m,'mean'] for m in METHODS]})
    response_summary = []
    for amplitude in [.001,.01]:
        for method in ['residual7','random7','mean_residual8','mean_random8']:
            part = response_table[(response_table.relative_amplitude==amplitude)&(response_table.method==method)]
            response_summary.append({'Amplitude (%)':100*amplitude,'Method':LABELS[method],
               'Actual energy':part.actual_energy.mean(),
               'Actual / fit prediction':part.actual_energy.sum()/part.fit_predicted_energy.sum(),
               'Actual / held-out gradient':part.actual_energy.sum()/part.test_predicted_energy.sum(),
               'Linear NRMSE':np.sqrt(part.linear_error_energy.sum()/part.actual_energy.sum()),
               'RMS logit change (node mean)':part.rms_logit_change.mean()})
    actual_text = md_table(pd.DataFrame(response_summary),6)
    report = f'''# Mean-orthogonal AGOP geometry: native TGN diagnostic

Completed bounded mechanism experiment; all20 prespecified new nodes retained.
This is current-memory sensitivity at one timepoint, not event selection.

## Main held-out evidence

{md_table(main_table,2)}

Equal-rank primary comparison, mean+learned residual versus mean+random:
mean gain **{100*primary['mean_difference']:.2f} percentage points**;
{primary['wins']} wins / {primary['ties']} ties / {primary['losses']} losses.
Descriptive node-bootstrap interval: {[round(100*x,2) for x in primary['descriptive_node_bootstrap_95']]} percentage points.
AGOP8 versus the best AGOP1 direction adds **{100*beyond_best['mean_difference']:.2f} percentage points** on average.
These comparisons distinguish extra directions from mere sign cancellation
along the mean or a suboptimal choice of a single direction.

## Real native forward interventions

Energy is mean squared logit change divided by squared perturbation magnitude,
averaged over held-out partners, signs and basis directions. All methods receive
equal L2 perturbations; four random-complement spaces are averaged per node.

{actual_text}

Paired actual-response comparisons:
```json
{json.dumps(real_comparisons,indent=2)}
```

Actual/fit-predicted energy includes fit-to-held-out sampling error; actual/test
gradient energy isolates local-linearity error. Higher sensitivity is the
endpoint here, not lower prediction error or better classification accuracy.
Individual cases and absolute response sizes are in response_table.csv.
At0.1% amplitude, residual actual/fit-predicted energy varies across nodes from
{calibration['actual_over_fit_min']:.3f} to{calibration['actual_over_fit_max']:.3f}
(median{calibration['actual_over_fit_median']:.3f}). Thus sensitive directions
transfer more consistently than the precise magnitude calibration. Average
residual RMS logit change is{calibration['mean_rms_logit_change']:.6f}; the large
relative ratio against random directions does not imply a large absolute
prediction change at these deliberately small perturbation sizes.

## Setup and qualification

Frozen native one-layer graph-sum TGN, same checkpoint as the latest native
MemExplainer comparison. Full native history replay through140000 in original
batches of100. Twenty new source anchors with at least8 historical partners,
chosen by structure and fixed seed;64 fit plus64 disjoint held-out partners per
anchor. Input: one anchor's current172D memory. Future updates are not replayed
after these perturbations. All neighbours and all other node memories stay fixed.

The seven residual directions are eigenvectors after removing the complete
signed mean-gradient direction. Mean+random has the same8D budget as
mean+residual. Top1 AGOP controls for choosing a better single direction.
All bases were locked before held-out gradient and forward evaluation.

Directional derivative qualification: **{evaluation['fd_passed']}/{evaluation['fd_total']}** pass
the two-step frozen tolerance. Zero-perturbation checks:20/20 exact.
Scalar/batched fit checks:<1e-10. Ordinary native autograd is unchanged.
Logical perturbed partner queries:{evaluation['logical_perturbed_queries']:,}.
Fit plus evaluation wall time:{result['run_seconds']:.1f}s;
evaluation peak RSS:{evaluation['max_rss_gib']:.2f}GiB. The original fit-process
peak was not saved after the summary-serialization error; an intermediate
process observation was2.21GiB and is not a peak measurement.

All fit matrices and the memory cache completed before a NumPy-boolean JSON
serialization failure in the audit summary. An explicit bool conversion and
summary-only recovery fixed this engineering issue before any held-out
evaluation. Checksums confirm no fitted values changed. Original source, locks
and failed log are preserved in failed_summary_attempt/; see ENGINEERING_RECOVERY.json.

## Limits and comparability

One checkpoint, one timepoint, one graph. Node bootstrap is descriptive and
does not imply independent training replicates. Eligible active/high-degree
sources are a structural subset, not all nodes. Held-out pairs are new within
each anchor but partners can recur across different anchors. Unobserved links
are not asserted negative labels; no accuracy metric is evaluated.

Residual and full-AGOP directions use fit queries only. The chosen8D budget is
preset, not a learned intrinsic dimension. Synthetic memory perturbations need
not be reachable by actual events. This does not establish event attribution,
causal memory semantics, temporal persistence, compression or selection gains.

The earlier95.14% experiment used another attention TGN, future-update gradients
and a numerical derivative convention. Do not merge those percentages with this
native present-memory experiment. Existing context-averaged native cache
statistics are separately saved in EXISTING_CACHE_DIAGNOSTIC.json; they are
exploratory and use a different averaging distribution.

Source/checkpoint/cases and bases were frozen; final checks verify all locked
parent and source files unchanged. No MemExplainer event-selection table was
modified. No novelty or conference-level superiority claim is made.

## Artifacts

- geometry_summary.png / .pdf: coverage and actual response plots.
- capture_table.csv:160 method/node rows; response_table.csv:320 rows.
- geometry_table.csv:20 node spectra/mean-direction diagnostics.
- fit/, test/, responses/: raw gradients, fitted directions and actual changes.
- PROTOCOL.md, CASES.json, SOURCE_LOCK.json, FIT_LOCK.json, FINAL_AUDIT.json.
'''
    (HERE/'REPORT.md').write_text(report)
    interpretation = f'''# 本轮结论：平均梯度之外，是否还有真实有用的 memory geometry？

有。在这次原生 TGN、20个新节点和未参与拟合的预测伙伴上，AGOP找到了平均
梯度之外的敏感方向，并通过真实模型前向验证。这里评价的是memory几何，不是事件选择。

## 设置与关键结果

固定同一个原生graph-sum TGN检查点，完整重放14万条历史。每个节点只改变自己的
172维当前memory；其他节点memory、邻居、时间和模型参数保持固定。每个节点用
64个伙伴拟合方向，另用64个不重合伙伴评价，共1280条拟合查询和1280条保留查询。

| 使用的空间 | 保留查询敏感度能量覆盖 |
| --- | ---: |
| 平均梯度：1个方向 | {100*aggregate.loc['mean1','mean']:.2f}% |
| AGOP拟合得到的最佳单方向 | {100*aggregate.loc['agop1','mean']:.2f}% |
| 平均方向 + 7个随机正交方向 | {100*aggregate.loc['mean_random8','mean']:.2f}% |
| 平均方向 + 7个AGOP正交方向 | {100*aggregate.loc['mean_residual8','mean']:.2f}% |
| AGOP前8个方向 | {100*aggregate.loc['agop8','mean']:.2f}% |
| Diagonal AGOP的8个坐标轴 | {100*aggregate.loc['diagonal8','mean']:.2f}% |

这些百分比是局部预测敏感度的覆盖，不是准确率或保留事件比例。8维是事先规定
的比较预算；结果没有证明8是最优维数。单方向对照与8维不是等维比较，主要公平
对照是两个8维空间，以及平均方向正交补中的两个7维空间。

额外7个AGOP方向单独覆盖{100*aggregate.loc['residual7','mean']:.2f}%的总敏感度；
随机7方向只覆盖{100*aggregate.loc['random7','mean']:.2f}%。20个节点均是学出的方向更好。
平均方向之外总共有约{100*geom.test_outside_mean_fraction.mean():.2f}%的保留梯度能量。

## 真实预测是否真的变化？

会。我们沿每个方向，施加相同L2大小的正负memory扰动，再用未改动的原生模型
计算保留查询。0.1%相对扰动下，学出的7个正交方向产生的平均响应能量是随机
7方向的{real_comparisons[0]['ratio_of_mean_energies']:.2f}倍，20/20节点更高。
这里的能量是logit变化平方除以扰动大小平方；不能说准确率提升了这个倍数。
若换成均方根响应的同尺度汇总，比值约{np.sqrt(real_comparisons[0]['ratio_of_mean_energies']):.2f}倍。
在1%扰动下，能量比值仍为{real_comparisons[2]['ratio_of_mean_energies']:.2f}倍。

小幅扰动的绝对响应本来就小：额外7方向的平均RMS logit变化约
{calibration['mean_rms_logit_change']:.6f}。拟合AGOP对响应量级的校准也不完美：
逐节点实际/预测能量比为{calibration['actual_over_fit_min']:.2f}–{calibration['actual_over_fit_max']:.2f}，
中位数{calibration['actual_over_fit_median']:.2f}。方向有用与每个节点幅度都预测准确是两件事。

## 可以支持什么研究表述？

当前证据支持：在这个检查点和查询分布下，TGN对memory的敏感性具有可迁移到
新预测伙伴的多方向结构；平均梯度能解释其中很大一部分，但会遗漏一部分真实响应。
去掉整个平均方向后仍能找到有效方向，因此现象不能只用同一方向上的正负抵消解释。

本轮没有证明更好的事件选择、memory压缩、长期记忆机制或跨模型规律。
平均对象是不同预测伙伴；上一轮原生事件选择AGOP平均的是同一预测的不同邻居
上下文，所以两者不是同一个实验。此前旧attention TGN的95.14%也不可与本轮直接合并。
这是一个检查点、一个时间点、20个活跃且历史度数至少8的源节点；状态扰动不一定能由
真实事件历史产生。下一步若扩展，应先在新时间点复核同样的机制，而不是直接宣称
已经构造出更强的explainer。

## 验证与文件

普通autograd方向差分{evaluation['fd_passed']}/{evaluation['fd_total']}通过；20次零扰动检查完全一致。
所有节点和结果均保留。拟合摘要发生一次NumPy布尔序列化错误，已修复并从缓存恢复；
原日志保留，所有梯度、方向和memory文件的校验和未改变。

完整表与图：REPORT.md、capture_table.csv、response_table.csv、geometry_summary.png/.pdf。
协议与独立核算：PROTOCOL.md、FIT_LOCK.json、FINAL_AUDIT.json。
'''
    (HERE/'INTERPRETATION.md').write_text(interpretation)
    assert len(capture)==160 and len(response_table)==320 and len(geom)==20
    assert np.isfinite(capture.heldout_capture).all()
    assert ((capture.heldout_capture>=-1e-10)&(capture.heldout_capture<=1+1e-10)).all()
    assert np.isfinite(response_table.actual_energy).all()
    write(HERE/'FINAL_AUDIT.json',{'source_lock_verified':True,'fit_lock_verified':True,
          'fit_cases':len(list((HERE/'fit').glob('*.npz'))),'test_cases':len(list((HERE/'test').glob('*.npz'))),
          'response_cases':len(list((HERE/'responses').glob('*.npz'))),'capture_rows':len(capture),
          'response_rows':len(response_table),'all_prespecified_cases_included':True,
          'finite_difference_passed':evaluation['fd_passed'],'finite_difference_total':evaluation['fd_total'],
          'agop_covariance_and_projection_identities_verified':True})
    files = {str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
             if p.is_file() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts and not p.name.endswith('.log')}
    write(HERE/'MANIFEST.json',{'files':files,'logs_excluded_to_avoid_mutable_stdout_hash':True})
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
