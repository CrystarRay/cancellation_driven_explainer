# TGAT signed historical paths: direction prediction and intervention

2026-10-14. Candidate-only computational mechanism experiment. Original two-layer TGAT Wikipedia/Reddit checkpoints, K=10, no model training.

**The predeclared natural recursive-residual direction gate passes on both new datasets' query sets.**
**The directed-intervention gate fails. Both datasets have sufficient preselected flip coverage, but actual reversal success is too low.**

## 先用简单的话说明这轮做了什么

我们选了 Wikipedia、Reddit 各 100 个从未用于前轮评估的新 query context。跟踪的 B 事件在 crossing 两侧都保留，并排除进入/退出的那两个边界事件。B 的作用用‘正常得分 − 去掉 B 后的得分’衡量，因此有正负号。

先问：如果去掉 B，只允许最上层重新聚合，而把下层历史表示固定，会发生什么？再问：如果允许下层历史表示也随 B 的删除而变化，多出来的变化朝哪个方向？主目标 R 就是第二部分；完整变化 C 则包含这两部分。

预测的做法是把各条历史路径的局部变化，乘以最终得分对该路径的敏感程度，再带符号相加。路径可以彼此增强，也可以抵消。Value、Key 和 root-state 路径分别记录。所有预测及干预对象锁定后，才运行完整的删除实验来核验。

然后只改变一段历史中‘哪个事件配哪个时间’，保持事件内容与时间集合，并将三种 replacement norm 匹配在 2% 内。事前选出预测会反向的案例，再核验是否真的反向；失败或接近零都保留。

**注意：这是使用模型内部计算的局部近似。** 它需要 crossing 前后两边的 baseline，以及局部历史删除计算；它不是只读一段原始历史就能预测的简单条件，也不是只看 crossing 前的预测。Jacobian 近似本身是已知数学工具。

| 新案例 | 历史路径部分 R 的方向预测 | 完整变化 C 的方向预测 | 事前选定反向干预的实际成功数 |
|---|---:|---:|---:|
| Wikipedia，100 queries | 88.9% [87.1,90.6] | 91.2% [89.8,92.6] | 10/43 |
| Reddit，100 queries | 89.8% [88.2,91.5] | 93.6% [92.4,94.7] | 10/42 |

方向准确率只在实际变化绝对值至少 .01 logit 的事件上计算；完整覆盖量、所有事件的误差和中性案例均在下文保留。新 context 泛化不等于新 checkpoint 或新架构泛化。

**和之前 Value 结果的关系：** 旧实验问‘把进入事件的哪条通路恢复，能让整组依赖读数更接近原来？’；这轮问‘删除另一个保留事件 B 时，哪些路径能预测它的作用变化？’。两者的干预对象、面板和指标不同。旧 88/100、85/100 正向恢复不能当作 Value 的因果贡献占比。

本轮只保留 Value 预测历史路径部分 R，准确率为 65.1%/35.3%；联合 root、Key、Value 则为 88.9%/89.8%。因此 How 需要考虑多条路径的带符号合成。与此同时，定向反转实验只成功 10/43、10/42，说明这个近似尚不能可靠地指导反转。我们推进了计算层面的 How 和方向预测，尚未建立简单的历史发生条件或 TGAT 特有的新定律。

## Question and fixed candidate

When the same historical event contributes through several routes, do the signed route contributions reinforce or cancel? Can that explicit computation forecast the direction of an event's changed role across the sampling boundary, and forecast a reversal caused by temporal rebinding at matched replacement magnitude?

We use a first-order Jacobian approximation: a route's local historical-state change multiplied by the top prediction's sensitivity to that route. Separate leaves identify root historical state, neighbor-Key, and neighbor-Value routes. Sum their signed contributions and add the exact frozen-message direct effect. The root route includes Query projection, its residual, and merger input, not just attention matching.

This is established local calculus used as a mechanistic forecast, not a new model, new explainer or demonstrated novel law. It needs unmasked outside AND inside baseline activations, top-only masks, and local one-layer counterfactuals. It is not an outside-only or raw-structure-only prediction. Preparation never evaluates the full masked query output; an explicit no-leakage test guards that boundary.

## Three targets that must stay separate

For historical event B, let d_t = baseline logit − full masked logit in condition t. Its **signed crossing change** is C=d_inside−d_outside. Its **absolute-importance change** is |d_inside|−|d_outside|. A positive signed change need not mean greater absolute importance.

The primary **recursive-history residual** is R=C−C_frozen, where C_frozen keeps the baseline lower representations during top event masks. The signed path forecast targets R; adding the frozen change forecasts C. Successful R prediction does not automatically establish complete signed-role or absolute-importance prediction.

Neutral tolerance is fixed at .01 logit. Direction accuracy uses events whose actual target magnitude is >=.01, with their coverage reported; all events remain in MAE/RMSE and three-class metrics. Confidence intervals resample entire query contexts, not individual events.

## New-case natural direction results

| New query set | Targeted readouts | Contexts with meaningful R | Meaningful R events | R direction accuracy [95% cluster CI] | Gate |
|---|---:|---:|---:|---:|---|
| Wikipedia, n=100 | 2332 | 100 | 1590 | 88.9% [87.1,90.6] | Pass |
| Reddit, n=100 | 2189 | 100 | 1665 | 89.8% [88.2,91.5] | Pass |

The natural gate required >=30 contexts with meaningful residuals, direction accuracy >=65%, lower CI >50%, and positive lower bound for paired residual-MAE improvement over direction-scrambled paths on both datasets. No coefficient fitting or orientation flip was used.

| Forecast target, all-path model | Wikipedia direction accuracy [95% CI] | Reddit direction accuracy [95% CI] |
|---|---:|---:|
| Recursive residual R | 88.9% [87.1,90.6] | 89.8% [88.2,91.5] |
| Complete signed crossing change C | 91.2% [89.8,92.6] | 93.6% [92.4,94.7] |
| Absolute-importance change | 88.7% [87.2,90.1] | 91.4% [90.0,92.8] |

## Path ablations and generic comparison

| R forecast | Wikipedia accuracy | Reddit accuracy | Wikipedia case-mean MAE | Reddit case-mean MAE |
|---|---:|---:|---:|---:|
| All signed paths | 88.9% [87.1,90.6] | 89.8% [88.2,91.5] | 0.02970 | 0.02200 |
| Neighbor-Value only | 65.1% [61.7,68.2] | 35.3% [31.2,39.4] | 0.03917 | 0.03740 |
| Root + neighbor-Key | 68.8% [66.0,71.6] | 81.8% [79.3,84.2] | 0.04699 | 0.02766 |
| Magnitude-preserving scrambled directions | 52.7% [50.2,55.2] | 47.8% [45.5,50.1] | 0.06813 | 0.05646 |
| Frozen-only: zero recursive residual | 0.0% [0.0,0.0] | 0.0% [0.0,0.0] | 0.05025 | 0.04202 |

Unsigned path counts and attention exposure forecast magnitude changes only; their metrics are preserved in the machine-readable analysis. They cannot legitimately be presented as signed-role forecasts. These simple reference scores are neither trained nor matched to the Jacobian forecast's counterfactual computation budget; their uncalibrated MAEs have different units and should not be treated as a fair learned-model comparison.

| Held-out set | R-MAE improvement over scrambled directions [95% paired CI] | Complete-C MAE improvement over frozen-only [95% paired CI] | Majority-sign reference on meaningful R |
|---|---:|---:|---:|
| Wikipedia | 0.03844 [0.03197,0.04554] | 0.02056 [0.01555,0.02603] | 51.1% |
| Reddit | 0.03446 [0.03041,0.03873] | 0.02003 [0.01693,0.02333] | 50.5% |

Positive MAE difference favors the path forecast. The majority reference is descriptive class imbalance on the evaluation set, not a tuned predictor. Three-class balanced accuracy, confusion matrices and rank correlations are also saved; high sign accuracy alone is not full calibration.

## Directed temporal intervention

Before labels, consider up to eight permutations satisfying the prior <=2% Value/Key norm calipers at both inside time points, with >=5% weighted-Value vector change. Forecast all targeted B events; preferentially lock the strongest predicted residual sign reversal with both predicted endpoints >=.01. Otherwise lock the largest predicted signed residual shift. Preserve no-match and no-predicted-flip cases.

During actual deletion, each surviving event keeps its assigned encoded lag by EVENT ID. This differs from reusing array positions after a deletion, which could silently change other event–time pairings. Joint content+time reordering is the algebraic null.

| Held-out set | Matched interventions /100 | Locked predicted R flips | Corresponding actual flips | Success [95% CI] | Directed gate |
|---|---:|---:|---:|---:|---|
| Wikipedia | 88 | 43 | 10 | 23.3% [11.6,37.2] | Fail: success rate |
| Reddit | 98 | 42 | 10 | 23.8% [11.9,38.1] | Fail: success rate |

A corresponding actual flip must reach .01 on both actual residual endpoints and match the two prechosen signs. Neutral/wrong-sign predictions are failures, never replaced. The directed gate requires the natural gate plus >=20 predicted-flip contexts, >=60% successes and lower CI >50% on both datasets. This concerns the recursive residual R, not necessarily the complete effect C or B's signed deletion effect itself.

Predicted residual-shift direction and equal-amplitude time-control margins are recorded for every matched intervention, including nonflip selections. Input/prediction-selected permutations estimate intervention capability in this subset, not natural-history prevalence.

## Time controls and failure diagnostics (descriptive)

The four equal-amplitude conditions were specified before outcomes. The following median summaries and flip-failure categories were added as descriptive reporting after label inspection; they do not modify the locked primary forecasts or gates. For each query, take the mean absolute recursive residual across its fixed targeted panel. Crossing excess subtracts the larger of the two time-control norms, case by case, before taking the median.

| New query set | Crossing residual norm | Outside time-control norm | Inside time-control norm | Crossing excess [95% query-bootstrap CI] |
|---|---:|---:|---:|---:|
| Wikipedia | 0.039683 | 0.001155 | 0.004360 | 0.034122 [0.027760,0.041937] |
| Reddit | 0.039140 | 0.000000 | 0.004049 | 0.033707 [0.030734,0.039130] |

Flip failures below are mutually exclusive in the stated order: original below tolerance, rebound below tolerance, original wrong sign, rebound wrong sign; otherwise success. These describe prediction failure, not a proven cause of that failure.

| New query set | Success | Original neutral | Rebound neutral | Original wrong sign | Rebound wrong sign |
|---|---:|---:|---:|---:|---:|
| Wikipedia | 10 | 10 | 4 | 6 | 13 |
| Reddit | 10 | 6 | 3 | 9 | 14 |

Matched-intervention residual-shift direction uses all matched cases with an actual shift magnitude >=.01, regardless of whether a flip was predicted:

- Wikipedia: 86.2% [76.6,94.6]; meaningful shifts 58/88; control-adjusted focal shift-norm median 0.010601.
- Reddit: 88.1% [79.3,95.5]; meaningful shifts 59/98; control-adjusted focal shift-norm median 0.008277.

## Actual route restoration

On a locked diagnostic panel (first two ancestor IDs, then up to three other IDs), full masked-query inference separately restores only neighbor-Value historical inputs or only the two root historical states. Event IDs align surviving root slots. Other routes retain their actual masked states. Compare the first-order route forecast with the observed change under these restorations.

| Restored route | Wikipedia route-effect direction accuracy | Reddit route-effect direction accuracy |
|---|---:|---:|
| Value | 93.4% [90.0,96.5] | 93.3% [89.6,96.6] |
| Root | 90.5% [83.3,96.8] | 90.3% [85.1,95.0] |

Restoration effects are conditional computational route interventions. They are not additive natural causal percentages or unique/minimal necessity proofs.

## Selection, integrity and scope

- Wikipedia: new 100 contexts exclude 318 previously used contexts and 349 targets. Development uses 20 already examined contexts without tuning. Maximum held-out/development numeric errors: `{"baseline_identity": 0.0, "exact_recomposition": 3.337860107421875e-06, "joint_null": 1.9073486328125e-06}`.
- Reddit: new 100 contexts exclude 200 previously used contexts and 200 targets. Development uses 20 already examined contexts without tuning. Maximum held-out/development numeric errors: `{"baseline_identity": 0.0, "exact_recomposition": 2.86102294921875e-06, "joint_null": 1.6093254089355469e-06}`.
- The targeted panel contains retained root events plus retained ancestors of the entering/departing packets, excluding A/X. It is neither the old safe-root panel nor a full historical stream. Root, ancestor, deep-only and shared-path strata are preserved in analysis; empty strata remain empty.
- All forecast files, panels, focal events and permutations were locked before new full-query deletion labels in either dataset. Both two-case smoke runs repeat exactly in the complete evaluation.
- All 51 regression checks pass, including separate Key/Value forward reconstruction, finite-difference derivative checks, exact local recomposition, empty-window native padding, event-ID-coherent ancestor deletion, joint null, narrow route restoration and an explicit ban on full masked-query calls during feature planning.
- Exact local-state recomposition is checked against actual masked full-query outputs only AFTER prediction locking. It is an identity diagnostic, not the predictive score. The local-linear forecast can fail even when recomposition is exact.
- Independent audit verifies selections/exclusions, hashes/archives, lock ordering, signed term sums and ablations, deterministic focal/permutation choice, clustered accuracy/MAE bootstrap, flip successes, numeric bounds and unchanged gates. This is an internal independent script, not external reproduction.
- Same original model checkpoints and time frame; new contexts may share history events/endpoints. Time rebinding is a branch-local activation intervention and may be off-manifold. Scalar matching leaves message direction and attention free; no trained architecture comparison or temporal-specific novelty follows.
- A successful Jacobian forecast validates a computational approximation. A simple raw-history trigger rule and proof of a distinct Recent-K × multilayer mechanism remain separate research claims.

## Artifacts

- [Frozen protocol](PREREG_TGAT_PATH_DIRECTION.md)
- [Prediction lock](results/tgat_path_direction_lock.json)
- [Analysis](results/tgat_path_direction_analysis.json), [independent audit](results/tgat_path_direction_audit.json)
- [Descriptive time controls and flip failures](results/tgat_path_direction_controls.json)
- [Commands](runs/tgat_path_direction/command.sh), [idea card](runs/tgat_path_direction/idea_card.md), [variant specification](runs/tgat_path_direction/variant_spec.json)
- [Postprocessing commands](runs/tgat_path_direction/postprocess.sh)
- [Slurm accounting](runs/tgat_path_direction/job_accounting.txt): 26024 completed in 16:30, single compute thread, peak RSS 2,219,668 KiB (about 2.12 GiB), exit 0. No failed main attempts.
- [Natural prediction plots](TGAT_PATH_DIRECTION.png), [directed intervention plots](TGAT_PATH_DIRECTION_INTERVENTION.png)
- Per-dataset `results/*_path_direction_{selection,predictions,smoke2,outcomes}.json` and exact source archives. Prior experiments are preserved.
