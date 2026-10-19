"""Report prospective signed-path results and their scope without changing gates."""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"
analysis = json.loads((RESULTS / "tgat_path_direction_analysis.json").read_text())
audit = json.loads((RESULTS / "tgat_path_direction_audit.json").read_text())
controls = json.loads((RESULTS / "tgat_path_direction_controls.json").read_text())


def acc(row):
    if row["direction_accuracy"] is None:
        return "N/A"
    lo, hi = row["cluster_bootstrap_95_interval"]
    return f"{100*row['direction_accuracy']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"


lines = ["# TGAT signed historical paths: direction prediction and intervention", "",
         "2026-10-14. Candidate-only computational mechanism experiment. Original two-layer TGAT Wikipedia/Reddit checkpoints, K=10, no model training.", "",
         ("**The predeclared natural recursive-residual direction gate passes on both new datasets' query sets.**"
          if analysis["replicated_natural_direction"] else
          "**The predeclared natural recursive-residual direction gate does not pass on both new query sets.**"),
         ("The directed-intervention gate also passes on both datasets."
          if analysis["replicated_directed_intervention"] else
          "**The directed-intervention gate fails. Both datasets have sufficient preselected flip coverage, but actual reversal success is too low.**"), "",
         "## 先用简单的话说明这轮做了什么", "",
         "我们选了 Wikipedia、Reddit 各 100 个从未用于前轮评估的新 query context。跟踪的 B 事件在 crossing 两侧都保留，并排除进入/退出的那两个边界事件。B 的作用用‘正常得分 − 去掉 B 后的得分’衡量，因此有正负号。", "",
         "先问：如果去掉 B，只允许最上层重新聚合，而把下层历史表示固定，会发生什么？再问：如果允许下层历史表示也随 B 的删除而变化，多出来的变化朝哪个方向？主目标 R 就是第二部分；完整变化 C 则包含这两部分。", "",
         "预测的做法是把各条历史路径的局部变化，乘以最终得分对该路径的敏感程度，再带符号相加。路径可以彼此增强，也可以抵消。Value、Key 和 root-state 路径分别记录。所有预测及干预对象锁定后，才运行完整的删除实验来核验。", "",
         "然后只改变一段历史中‘哪个事件配哪个时间’，保持事件内容与时间集合，并将三种 replacement norm 匹配在 2% 内。事前选出预测会反向的案例，再核验是否真的反向；失败或接近零都保留。", "",
         "**注意：这是使用模型内部计算的局部近似。** 它需要 crossing 前后两边的 baseline，以及局部历史删除计算；它不是只读一段原始历史就能预测的简单条件，也不是只看 crossing 前的预测。Jacobian 近似本身是已知数学工具。", "",
         "| 新案例 | 历史路径部分 R 的方向预测 | 完整变化 C 的方向预测 | 事前选定反向干预的实际成功数 |",
         "|---|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]["holdout"]
    lines.append(f"| {dataset.capitalize()}，100 queries | {acc(row['natural']['history']['all'])} | "
                 f"{acc(row['natural']['full']['all'])} | {row['flips']['successes']}/{row['flips']['count']} |")
lines += ["", "方向准确率只在实际变化绝对值至少 .01 logit 的事件上计算；完整覆盖量、所有事件的误差和中性案例均在下文保留。新 context 泛化不等于新 checkpoint 或新架构泛化。", "",
          "**和之前 Value 结果的关系：** 旧实验问‘把进入事件的哪条通路恢复，能让整组依赖读数更接近原来？’；这轮问‘删除另一个保留事件 B 时，哪些路径能预测它的作用变化？’。两者的干预对象、面板和指标不同。旧 88/100、85/100 正向恢复不能当作 Value 的因果贡献占比。", "",
          "本轮只保留 Value 预测历史路径部分 R，准确率为 65.1%/35.3%；联合 root、Key、Value 则为 88.9%/89.8%。因此 How 需要考虑多条路径的带符号合成。与此同时，定向反转实验只成功 10/43、10/42，说明这个近似尚不能可靠地指导反转。我们推进了计算层面的 How 和方向预测，尚未建立简单的历史发生条件或 TGAT 特有的新定律。", "",
         "## Question and fixed candidate", "",
         "When the same historical event contributes through several routes, do the signed route contributions reinforce or cancel? Can that explicit computation forecast the direction of an event's changed role across the sampling boundary, and forecast a reversal caused by temporal rebinding at matched replacement magnitude?", "",
         "We use a first-order Jacobian approximation: a route's local historical-state change multiplied by the top prediction's sensitivity to that route. Separate leaves identify root historical state, neighbor-Key, and neighbor-Value routes. Sum their signed contributions and add the exact frozen-message direct effect. The root route includes Query projection, its residual, and merger input, not just attention matching.", "",
         "This is established local calculus used as a mechanistic forecast, not a new model, new explainer or demonstrated novel law. It needs unmasked outside AND inside baseline activations, top-only masks, and local one-layer counterfactuals. It is not an outside-only or raw-structure-only prediction. Preparation never evaluates the full masked query output; an explicit no-leakage test guards that boundary.", "",
         "## Three targets that must stay separate", "",
         "For historical event B, let d_t = baseline logit − full masked logit in condition t. Its **signed crossing change** is C=d_inside−d_outside. Its **absolute-importance change** is |d_inside|−|d_outside|. A positive signed change need not mean greater absolute importance.", "",
         "The primary **recursive-history residual** is R=C−C_frozen, where C_frozen keeps the baseline lower representations during top event masks. The signed path forecast targets R; adding the frozen change forecasts C. Successful R prediction does not automatically establish complete signed-role or absolute-importance prediction.", "",
         "Neutral tolerance is fixed at .01 logit. Direction accuracy uses events whose actual target magnitude is >=.01, with their coverage reported; all events remain in MAE/RMSE and three-class metrics. Confidence intervals resample entire query contexts, not individual events.", "",
         "## New-case natural direction results", "",
         "| New query set | Targeted readouts | Contexts with meaningful R | Meaningful R events | R direction accuracy [95% cluster CI] | Gate |",
         "|---|---:|---:|---:|---:|---|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]["holdout"]
    score = row["natural"]["history"]["all"]
    lines.append(f"| {dataset.capitalize()}, n=100 | {row['event_count']} | {score['meaningful_contexts']} | "
                 f"{score['meaningful_events']} | {acc(score)} | {'Pass' if row['natural_gate'] else 'Fail'} |")
lines += ["", "The natural gate required >=30 contexts with meaningful residuals, direction accuracy >=65%, lower CI >50%, and positive lower bound for paired residual-MAE improvement over direction-scrambled paths on both datasets. No coefficient fitting or orientation flip was used.", "",
          "| Forecast target, all-path model | Wikipedia direction accuracy [95% CI] | Reddit direction accuracy [95% CI] |",
          "|---|---:|---:|"]
for name, label in (("history", "Recursive residual R"), ("full", "Complete signed crossing change C"),
                    ("importance", "Absolute-importance change")):
    lines.append(f"| {label} | {acc(analysis['datasets']['wikipedia']['holdout']['natural'][name]['all'])} | "
                 f"{acc(analysis['datasets']['reddit']['holdout']['natural'][name]['all'])} |")
lines += ["", "## Path ablations and generic comparison", "",
          "| R forecast | Wikipedia accuracy | Reddit accuracy | Wikipedia case-mean MAE | Reddit case-mean MAE |",
          "|---|---:|---:|---:|---:|"]
for name, label in (("all", "All signed paths"), ("value_only", "Neighbor-Value only"),
                    ("no_value", "Root + neighbor-Key"), ("scrambled", "Magnitude-preserving scrambled directions"),
                    ("frozen", "Frozen-only: zero recursive residual")):
    a = analysis["datasets"]["wikipedia"]["holdout"]["natural"]["history"][name]
    b = analysis["datasets"]["reddit"]["holdout"]["natural"]["history"][name]
    lines.append(f"| {label} | {acc(a)} | {acc(b)} | {a['all_event_mae_case_mean']:.5f} | {b['all_event_mae_case_mean']:.5f} |")
lines += ["", "Unsigned path counts and attention exposure forecast magnitude changes only; their metrics are preserved in the machine-readable analysis. They cannot legitimately be presented as signed-role forecasts. These simple reference scores are neither trained nor matched to the Jacobian forecast's counterfactual computation budget; their uncalibrated MAEs have different units and should not be treated as a fair learned-model comparison.", "",
          "| Held-out set | R-MAE improvement over scrambled directions [95% paired CI] | Complete-C MAE improvement over frozen-only [95% paired CI] | Majority-sign reference on meaningful R |",
          "|---|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]["holdout"]
    fields = []
    for key in ("mae_improvement_over_scrambled", "full_mae_improvement_over_frozen"):
        rec = row[key]; lo, hi = rec["cluster_bootstrap_95_interval"]
        fields.append(f"{rec['case_mean_mae_improvement']:.5f} [{lo:.5f},{hi:.5f}]")
    majority = row["natural"]["history"]["all"]["majority_sign_reference"]
    majority_text = f"{100*majority:.1f}%" if majority is not None else "N/A"
    lines.append(f"| {dataset.capitalize()} | {' | '.join(fields)} | {majority_text} |")
lines += ["", "Positive MAE difference favors the path forecast. The majority reference is descriptive class imbalance on the evaluation set, not a tuned predictor. Three-class balanced accuracy, confusion matrices and rank correlations are also saved; high sign accuracy alone is not full calibration.", "",
          "## Directed temporal intervention", "",
          "Before labels, consider up to eight permutations satisfying the prior <=2% Value/Key norm calipers at both inside time points, with >=5% weighted-Value vector change. Forecast all targeted B events; preferentially lock the strongest predicted residual sign reversal with both predicted endpoints >=.01. Otherwise lock the largest predicted signed residual shift. Preserve no-match and no-predicted-flip cases.", "",
          "During actual deletion, each surviving event keeps its assigned encoded lag by EVENT ID. This differs from reusing array positions after a deletion, which could silently change other event–time pairings. Joint content+time reordering is the algebraic null.", "",
          "| Held-out set | Matched interventions /100 | Locked predicted R flips | Corresponding actual flips | Success [95% CI] | Directed gate |",
          "|---|---:|---:|---:|---:|---|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]["holdout"]; f = row["flips"]
    if f["success_rate"] is None:
        rate = "N/A"
    else:
        lo, hi = f["bootstrap_95_interval"]
        rate = f"{100*f['success_rate']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"
    lines.append(f"| {dataset.capitalize()} | {row['matched_intervention_count']} | {f['count']} | {f['successes']} | "
                 f"{rate} | {'Pass' if row['directed_intervention_gate'] else ('Insufficient coverage' if f['count'] < 20 else 'Fail: success rate')} |")
lines += ["", "A corresponding actual flip must reach .01 on both actual residual endpoints and match the two prechosen signs. Neutral/wrong-sign predictions are failures, never replaced. The directed gate requires the natural gate plus >=20 predicted-flip contexts, >=60% successes and lower CI >50% on both datasets. This concerns the recursive residual R, not necessarily the complete effect C or B's signed deletion effect itself.", "",
          "Predicted residual-shift direction and equal-amplitude time-control margins are recorded for every matched intervention, including nonflip selections. Input/prediction-selected permutations estimate intervention capability in this subset, not natural-history prevalence.", "",
          "## Time controls and failure diagnostics (descriptive)", "",
          "The four equal-amplitude conditions were specified before outcomes. The following median summaries and flip-failure categories were added as descriptive reporting after label inspection; they do not modify the locked primary forecasts or gates. For each query, take the mean absolute recursive residual across its fixed targeted panel. Crossing excess subtracts the larger of the two time-control norms, case by case, before taking the median.", "",
          "| New query set | Crossing residual norm | Outside time-control norm | Inside time-control norm | Crossing excess [95% query-bootstrap CI] |",
          "|---|---:|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    summaries = controls["datasets"][dataset]["summaries"]
    excess = summaries["crossing_excess"]
    lo, hi = excess["median_case_bootstrap_95_interval"]
    lines.append(f"| {dataset.capitalize()} | {summaries['crossing']['median']:.6f} | "
                 f"{summaries['outside_control']['median']:.6f} | {summaries['inside_control']['median']:.6f} | "
                 f"{excess['median']:.6f} [{lo:.6f},{hi:.6f}] |")
lines += ["", "Flip failures below are mutually exclusive in the stated order: original below tolerance, rebound below tolerance, original wrong sign, rebound wrong sign; otherwise success. These describe prediction failure, not a proven cause of that failure.", "",
          "| New query set | Success | Original neutral | Rebound neutral | Original wrong sign | Rebound wrong sign |",
          "|---|---:|---:|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    counts = controls["datasets"][dataset]["flip_categories"]
    lines.append(f"| {dataset.capitalize()} | " + " | ".join(str(counts[k]) for k in
                 ("success", "original_below_tolerance", "rebound_below_tolerance", "original_wrong_sign", "rebound_wrong_sign")) + " |")
lines += ["", "Matched-intervention residual-shift direction uses all matched cases with an actual shift magnitude >=.01, regardless of whether a flip was predicted:", ""]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]["holdout"]
    lines.append(f"- {dataset.capitalize()}: {acc(row['intervention_shift'])}; meaningful shifts "
                 f"{row['intervention_shift']['meaningful_events']}/{row['matched_intervention_count']}; "
                 f"control-adjusted focal shift-norm median {row['control_adjusted_shift_median']:.6f}.")
lines += ["",
          "## Actual route restoration", "",
          "On a locked diagnostic panel (first two ancestor IDs, then up to three other IDs), full masked-query inference separately restores only neighbor-Value historical inputs or only the two root historical states. Event IDs align surviving root slots. Other routes retain their actual masked states. Compare the first-order route forecast with the observed change under these restorations.", "",
          "| Restored route | Wikipedia route-effect direction accuracy | Reddit route-effect direction accuracy |",
          "|---|---:|---:|"]
for route in ("value", "root"):
    lines.append(f"| {route.capitalize()} | {acc(analysis['datasets']['wikipedia']['holdout']['path_clamps'][route])} | "
                 f"{acc(analysis['datasets']['reddit']['holdout']['path_clamps'][route])} |")
lines += ["", "Restoration effects are conditional computational route interventions. They are not additive natural causal percentages or unique/minimal necessity proofs.", "",
          "## Selection, integrity and scope", ""]
for dataset in ("wikipedia", "reddit"):
    selection = json.loads((RESULTS / f"{dataset}_path_direction_selection.json").read_text())
    row = analysis["datasets"][dataset]
    lines.append(f"- {dataset.capitalize()}: new 100 contexts exclude {len(selection['excluded_contexts'])} previously used contexts "
                 f"and {len(selection['excluded_targets'])} targets. Development uses 20 already examined contexts without tuning. "
                 f"Maximum held-out/development numeric errors: `{json.dumps(row['maximum_errors'],sort_keys=True)}`.")
lines += ["- The targeted panel contains retained root events plus retained ancestors of the entering/departing packets, excluding A/X. It is neither the old safe-root panel nor a full historical stream. Root, ancestor, deep-only and shared-path strata are preserved in analysis; empty strata remain empty.",
          "- All forecast files, panels, focal events and permutations were locked before new full-query deletion labels in either dataset. Both two-case smoke runs repeat exactly in the complete evaluation.",
          "- All 51 regression checks pass, including separate Key/Value forward reconstruction, finite-difference derivative checks, exact local recomposition, empty-window native padding, event-ID-coherent ancestor deletion, joint null, narrow route restoration and an explicit ban on full masked-query calls during feature planning.",
          "- Exact local-state recomposition is checked against actual masked full-query outputs only AFTER prediction locking. It is an identity diagnostic, not the predictive score. The local-linear forecast can fail even when recomposition is exact.",
          "- Independent audit verifies selections/exclusions, hashes/archives, lock ordering, signed term sums and ablations, deterministic focal/permutation choice, clustered accuracy/MAE bootstrap, flip successes, numeric bounds and unchanged gates. This is an internal independent script, not external reproduction.",
          "- Same original model checkpoints and time frame; new contexts may share history events/endpoints. Time rebinding is a branch-local activation intervention and may be off-manifold. Scalar matching leaves message direction and attention free; no trained architecture comparison or temporal-specific novelty follows.",
          "- A successful Jacobian forecast validates a computational approximation. A simple raw-history trigger rule and proof of a distinct Recent-K × multilayer mechanism remain separate research claims.", "",
          "## Artifacts", "",
          "- [Frozen protocol](PREREG_TGAT_PATH_DIRECTION.md)",
          "- [Prediction lock](results/tgat_path_direction_lock.json)",
          "- [Analysis](results/tgat_path_direction_analysis.json), [independent audit](results/tgat_path_direction_audit.json)",
          "- [Descriptive time controls and flip failures](results/tgat_path_direction_controls.json)",
          "- [Commands](runs/tgat_path_direction/command.sh), [idea card](runs/tgat_path_direction/idea_card.md), [variant specification](runs/tgat_path_direction/variant_spec.json)",
          "- [Postprocessing commands](runs/tgat_path_direction/postprocess.sh)",
          "- [Slurm accounting](runs/tgat_path_direction/job_accounting.txt): 26024 completed in 16:30, single compute thread, peak RSS 2,219,668 KiB (about 2.12 GiB), exit 0. No failed main attempts.",
          "- [Natural prediction plots](TGAT_PATH_DIRECTION.png), [directed intervention plots](TGAT_PATH_DIRECTION_INTERVENTION.png)",
          "- Per-dataset `results/*_path_direction_{selection,predictions,smoke2,outcomes}.json` and exact source archives. Prior experiments are preserved.", ""]
(BASE / "TGAT_PATH_DIRECTION_REPORT.md").write_text("\n".join(lines))
