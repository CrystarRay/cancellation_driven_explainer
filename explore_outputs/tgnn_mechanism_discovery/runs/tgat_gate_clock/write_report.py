"""Report the falsification decision and exact oracle without relabeling them."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/"results"


def read(name): return json.loads((RESULTS/name).read_text())


gate=read("tgat_gate_clock_analysis.json")
oracle=read("tgat_reversal_oracle_analysis.json")
audit=read("tgat_gate_clock_audit.json")
assert audit["status"]=="PASS"


def interval(record):
    lo,hi=record["bootstrap_95_interval"]
    return f"{record['median']:.6f} [{lo:.6f},{hi:.6f}]"


lines=["# TGAT aggressive mechanism test: gate × clock and exact reversal oracle","",
       "2026-10-15. Two original frozen TGAT checkpoints, two layers, K=10; Wikipedia/Reddit each 100 examined query contexts. No training or TGN experiment.","",
       "## 中文结论与实验直觉","",
       ("**预定的强 temporal-recursive interaction 门槛在两组数据上通过。**" if gate["replicated_strong_interaction"] else
        "**预定的强 temporal-recursive interaction 门槛两组均未通过，停止推进这个强特有效应主张。**"),"",
       "这轮把‘换入哪个邻居’和‘时间变了多少’拆开。在相同事件对上，比较下面四格；另外两端各保留一个等幅时间 control：","",
       "| | 旧采样名单 | 新采样名单 |","|---|---|---|",
       "| 旧时间 | 原始 outside | 普通强制换入：时间不动 |",
       "| 新时间 | 强制保留旧名单：只改变时间 | 自然 crossing inside |","",
       "每格再比较完整模型删除读数与删除时冻结下层历史表示的读数。这样可以区分固定时间换一个邻居就能产生的变化，和‘时间 × 换入’额外带来的递归交互。强制采样同步作用于顶层和 lower root-state 分支；其余采样保持原生语义。","",
       "### 1. 额外递归交互是否足够强？","",
       "| 数据集 | 扣除时间 controls 后的额外交互中位数 [95% CI] | 超过 .01 logit 的 cases | 强度 gate |",
       "|---|---:|---:|---|"]
for dataset in ("wikipedia","reddit"):
    row=gate["datasets"][dataset]; p=row["primary_recursive_excess"]
    lines.append(f"| {dataset.capitalize()} | {interval(p)} | {p['above_point01_count']}/100 | {'通过' if row['strong_interaction_gate'] else '失败'} |")
lines += ["","预定门槛要求两组各自满足：中位数≥.01、至少60/100 cases>.01、bootstrap 中位数下界>0。它是本研究事先选择的实际效应门槛，不是普遍常数。小而非零的效应保留报告；门槛失败不能解释为严格等价或所有时间机制都不存在。","",
          "### 2. 固定时间换邻居，能复现多少自然 crossing 模式？","",
          "| 数据集 | 自然 crossing 完整变化 norm 中位数 | 固定时间换入 norm 中位数 | 两向量 cosine 中位数 | 两向量 NL1 distance 中位数 |",
          "|---|---:|---:|---:|---:|"]
for dataset in ("wikipedia","reddit"):
    row=gate["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | {row['summary']['full']['C']['median']:.6f} | {row['summary']['full']['G']['median']:.6f} | "
                 f"{row['natural_generic']['full']['natural_generic_cosine']['median']:.4f} | {row['natural_generic']['full']['natural_generic_nl1']['median']:.4f} |")
lines += ["","在这些案例中，固定时间换入同一事件已得到与自然 crossing 很接近的完整作用变化模式；额外递归交互相对时间 controls 的总体增量没有成立。Cosine 描述方向模式，NL1 描述归一化向量差异；cosine=.99 不能解释成‘解释了99%’。这个对照只检验同一对 A/X 的固定时间强制 admission，不代表所有普通 GNN 的替换行为。","",
          "### 3. 原先反转失败，是选错了，还是根本没有机会？","",
          "下表只看上一轮**事前预测会反转**的固定案例。除第一行外，结果都是看过真实 outcomes 后的 oracle 机会数，绝不是预测准确率。候选为事前固定的最多64个重排，其中只有满足原先输入筛选与两时点 norm caliper 的项进入实际 oracle。","",
          "| 固定案例中的机会 | Wikipedia | Reddit |","|---|---:|---:|"]
for key,label in (("locked_corresponding_predicted_flip","原先锁定对象和重排，实际符合预测的反转"),
                  ("original8_same_focal","保持原 B，从原先最多8个候选里事后选择"),
                  ("original8_any_event","从原先候选里事后选择 B 和重排"),
                  ("pool64_any_event","从完整合格候选池里事后选择 B 和重排"),
                  ("pool64_control_qualified","完整池中还通过时间 control 的反转")):
    cells=[]
    for dataset in ("wikipedia","reddit"):
        row=oracle["datasets"][dataset]["previous_predicted_flips"]
        cells.append(f"{row['capability_counts'][key]}/{row['case_count']}")
    lines.append(f"| {label} | {' | '.join(cells)} |")
lines += ["","反转仍要求原始和 rebound 的历史 residual R 的绝对值均≥.01且符号相反。Oracle 的额外机会只能定位到原选择策略没有利用的空间；它不能证明一阶近似失败的具体原因，也不证明存在可事前预测的可靠控制策略。候选池中没有反转也不是任意历史干预下不可能反转。","",
          "| 全部既有100例 | Wikipedia | Reddit |","|---|---:|---:|"]
for key,label in (("original8_same_focal","原 B 在旧候选中可反转"),("original8_any_event","旧候选中至少一个 B 可反转"),
                  ("pool64_any_event","完整合格池中至少一个 B 可反转"),("pool64_control_qualified","完整池中有 control-qualified 反转")):
    lines.append(f"| {label} | {oracle['datasets']['wikipedia']['all_cases']['capability_counts'][key]}/100 | "
                 f"{oracle['datasets']['reddit']['all_cases']['capability_counts'][key]}/100 |")
lines += ["","### 4. 是否进入新案例验证？","",f"冻结决策：`{gate['stage_C_decision']}`。","",
          ("下一阶段必须先锁定唯一 fanout 条件与新案例预测，再计算 outcomes。" if gate["stage_C_eligible"] else
           "按照事先约定，本轮不消耗新的100+100 holdout 来挽救未达门槛的主张。固定结构属性及其 variation 仍完整保存；不追加替代属性搜索。"),"",
          "因此，本轮能决定这个强研究主张是否值得继续，不能把已有高方向准确率、普通替换响应或 oracle 成功换称为 TGAT 特有的新机制。原始采样重组行为及多路径计算预测的证据仍保留。","",
          "## Exact estimands and controls","",
          "For each retained B, d(g,t)=baseline logit−masked logit. C=d(1,t2)−d(0,t1), G=d(1,t1)−d(0,t1), T=d(0,t2)−d(0,t1), and I=[d(1,t2)−d(0,t2)]−[d(1,t1)−d(0,t1)]. The exact signed identity is C=G+T+I. The recursive vector is full−frozen, not a norm difference or a causal percentage.","",
          "Primary per-query excess is mean(abs(I_recursive)) minus max of the outside/inside equal-amplitude gate-effect difference norms. Bootstrap resamples100 whole queries,10,000 times, seed20261015. Readouts within a query are not independent replicates. Natural signed changes are distinct from changes in absolute importance.","",
          "| Dataset | C_recursive norm | G_recursive norm | I_recursive norm | Outside interaction control | Inside interaction control |",
          "|---|---:|---:|---:|---:|---:|"]
for dataset in ("wikipedia","reddit"):
    row=gate["datasets"][dataset]["summary"]["recursive"]
    lines.append(f"| {dataset.capitalize()} | "+" | ".join(f"{row[key]['median']:.6f}" for key in ("C","G","I","outside_control","inside_control"))+" |")
lines += ["","## Scope, selection and integrity","",
          "- These100+100 queries were evaluated before. Stage A/B are new exploratory counterfactuals on examined contexts, not a new holdout. Original path-direction results, sources and labels remain unchanged.",
          "- Root sample membership is forced at the query node/cutoff at every recursive depth. Retiming remains global and all other queries use native strict-before-cutoff recent-K. Only visible events can be forced. The forced counterfactual is not necessarily a naturally reachable graph.",
          "- Fixed root membership includes the root-state branch; deleting B masks the already-selected membership and pads after selection. No backfill. The same event-ID panel is used in all8 cells and both full/frozen comparisons.",
          "- The targeted panel contains natural retained roots and A/X lower ancestors, then intersects ALL8 baseline fields and excludes A/X. It differs from earlier full, safe-root and path-direction panels; outcomes are raw logit/readout units.",
          "- Frozen comparator preserves the trained upper attention, normalization, mergers and decoder. It freezes lower states during B deletion separately in each baseline cell; it is not a separately trained one-layer architecture.",
          "- Gate×clock factorial holds entering/departing identities fixed. It intentionally allows time-dependent changes in representation norms and directions; norm matching applies to the separate oracle rebinding experiment.",
          "- Oracle uses the previously locked input-geometry screen plus native <=2% Value, attention-weighted-Value and Key gap-norm checks at both inside times. >=5% relative weighted-Value-vector change and >=half slots moved are retained at crossing_inside. All passing and failing candidate records are saved.",
          "- Oracle exact updated-state replay is an outcome computation. Native full deletion validates the selected example per case and previous locked interventions; coherent joint-null stays native-equivalent under ancestor deletion. None of these outcomes are called forecasts.",
          "- Control-qualified reversal additionally requires residual-shift magnitude minus the larger organization-induced time-control shift >=.01. Candidate choice and event choice in oracle summaries are explicitly outcome informed.",
          "- The fixed structural score counts retained root-neighbor packets whose lower event-ID SET changes under specified retiming while gate is fixed; it uses no embeddings/logits/gradients. Reordering alone is ignored. No alternate property search is authorized by a failed gate.",
          "- Same datasets/checkpoints/test frame, possible shared histories/endpoints; no new-checkpoint, architecture, future-time or global novelty claim. Case bootstrap intervals are descriptive in this shared-history setting.",
          "- All58 regression checks pass. Each stage's smoke2 cases per dataset repeat exactly in the complete100. All source/asset/plan locks precede new outcomes. Independent audit checks archived hashes, fixed panels, natural diagonals, factorial vectors, bootstrap, gates, all oracle candidate arithmetic, nested capability counts, native validations and lock ordering.","",
          "| Dataset | Final panel range | Gate maximum errors | Oracle maximum errors | Fixed fanout nonzero cases |",
          "|---|---:|---|---|---:|"]
for dataset in ("wikipedia","reddit"):
    plans=read(f"{dataset}_gate_clock_plans.json")["cases"]
    row=gate["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | {min(len(p['panel']) for p in plans)}–{max(len(p['panel']) for p in plans)} | "
                 f"`{json.dumps(row['maximum_errors'],sort_keys=True)}` | `{json.dumps(oracle['datasets'][dataset]['maximum_errors'],sort_keys=True)}` | "
                 f"{row['fanout_nonzero']}/100 |")
lines += ["", "Oracle workload (outcome-informed evaluations, not independent cases):", ""]
for dataset in ("wikipedia","reddit"):
    row=oracle["datasets"][dataset]["all_cases"]
    lines.append(f"- {dataset.capitalize()}: {row['original_tested_total']} original tested candidate/query pairs; "
                 f"{row['eligible_candidate_total']} eligible full-pool pairs; {row['no_eligible_cases']}/100 queries without an eligible candidate.")
lines += ["","## Artifacts","",
          "- [Frozen protocol](PREREG_TGAT_GATE_CLOCK.md), [idea card](runs/tgat_gate_clock/idea_card.md), [variant specification](runs/tgat_gate_clock/variant_spec.json)",
          "- [Gate analysis](results/tgat_gate_clock_analysis.json), [oracle analysis](results/tgat_reversal_oracle_analysis.json), [independent audit](results/tgat_gate_clock_audit.json)",
          "- [Gate-clock figure](TGAT_GATE_CLOCK.png), [oracle figure](TGAT_REVERSAL_ORACLE.png); PDF copies use the same names.",
          "- [Gate commands](runs/tgat_gate_clock/gate_command.sh), [oracle commands](runs/tgat_gate_clock/oracle_command.sh), [postprocessing](runs/tgat_gate_clock/postprocess.sh), [job accounting](runs/tgat_gate_clock/job_accounting.txt)",
          "- Raw `results/{dataset}_{gate_clock,reversal_oracle}_{plans,lock,smoke2,outcomes}.json`, progress files and exact source archives; all original path-direction outputs preserved.",""]
(BASE/"TGAT_GATE_CLOCK_REPORT.md").write_text("\n".join(lines))
