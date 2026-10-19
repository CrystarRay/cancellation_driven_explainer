"""Report exact physical-history interference separately from its failed rule."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
RESULTS=BASE/"results"


def read(name): return json.loads((RESULTS/name).read_text())


development=read("tgat_exact_cancellation_analysis.json")
fresh=read("tgat_cancellation_condition_analysis.json")
models=read("tgat_cancellation_condition_models.json")
assert read("tgat_exact_cancellation_audit.json")["status"]=="PASS"
assert read("tgat_cancellation_condition_audit.json")["status"]=="PASS"
validation=read("tgat_cancellation_positive_validation.json")


def rate(record):
    if record["mean"] is None: return "N/A"
    lo,hi=record["bootstrap_95_interval"]
    return f"{100*record['mean']:.1f}% [{100*lo:.1f},{100*hi:.1f}]"


def numeric(record,key="mean",ci="bootstrap_95_interval"):
    if record[key] is None: return "N/A"
    lo,hi=record[ci]
    return f"{record[key]:.5f} [{lo:.5f},{hi:.5f}]"


lines=["# Exact cancellation between reused historical paths in TGAT","",
       "2026-10-15. Candidate-only controlled mechanism study. Original two-layer TGAT Wikipedia/Reddit checkpoints, K=10. No TGAT training, TGN experiment or temporal-specificity claim.","",
       ("**Exact physical-history cancellation and its context modulation replicate on both new100-query sets.**"
        if fresh["replicated_causal_existence"] and fresh["replicated_modulation"] else
        "**The exact cancellation/context-modulation hypothesis does not replicate on both new100-query sets.**"),
       ("The fixed surrounding-history overlap condition also passes both new sets."
        if fresh["replicated_condition"] else
        "**The predeclared positive surrounding-history overlap condition fails.** Its direction was kept fixed; no inverse-score rescue or alternate-property search was performed."),"",
       "## Plain-language result","",
       "The same old event B can appear in several lower-history packets used by the model. Deleting B changes all those packets. We allow that deletion to change one packet, only the other packets, or all packets, while keeping the direct top-level deletion identical. We measure the exact trained model in each case.","",
       "A cancellation qualifies only when the two indirect effects oppose each other, each has absolute magnitude at least .01 logit, and blocking one group increases both the indirect effect's magnitude AND the event's complete deletion-effect magnitude by at least .01. Unmasked predictions are identical across route interventions within each context. Context changes themselves may change the unmasked prediction.","",
       "The focal physical packet was selected by its local state-change norm before inspecting route outcomes, then kept fixed by event ID across contexts. We did not search route outcomes for the best packet. The other side of the partition contains every other effective packet using B.","",
       "## New-query replication","",
       "| New query set | Eligible event–query readouts | Qualified readouts | Queries with >=1 cancellation | Query-weighted eligible-readout rate [95% CI] | Existence / prevalence gates |",
       "|---|---:|---:|---:|---:|---|"]
for dataset in ("wikipedia","reddit"):
    row=fresh["datasets"][dataset]["exact_cancellation"]
    lines.append(f"| {dataset.capitalize()}, n=100 | {row['eligible_events']} | {row['qualified_events']} | {row['qualified_contexts']}/100 | "
                 f"{rate(row['eligible_query_weighted_rate'])} | {'Pass' if row['causal_existence_gate'] else 'Fail'} / {'Pass' if row['prevalence_gate'] else 'Fail'} |")
lines += ["","Readouts are event–query pairs, not independent stream events. Eligibility requires at least two physical packets and a stable focal packet. The rate averages the qualified fraction within each eligible query, then across queries. It is not a percentage of model influence or a prevalence estimate over all historical events.","",
          "The existence gate required >=10 distinct queries with a qualified cancellation per dataset. The stronger prevalence descriptor required >=30 queries, query-weighted rate>=20%, and lower CI>10%. These thresholds were frozen before route outcomes.","",
          "| Examined development set | Eligible readouts | Qualified readouts | Qualifying queries | Query-weighted rate [95% CI] |",
          "|---|---:|---:|---:|---:|"]
for dataset in ("wikipedia","reddit"):
    row=development["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()}, n=100 | {row['eligible_events']} | {row['qualified_events']} | {row['qualified_contexts']}/100 | {rate(row['eligible_query_weighted_rate'])} |")
lines += ["","## A concrete exact example from each new set","",
          "For illustration, choose the first qualified old-context readout in the first new query containing one, in the locked query/event order. This choice uses outcomes and is ONLY an illustration, never a predictive success. Additional native inference verified the first positive readout in EVERY qualifying new query.","",
          "| Dataset / target query / B | Focal packet | Frozen direct effect d0 | Only focal changes dp | Only other packets change dc | All packets change da | Gain in complete effect magnitude |",
          "|---|---|---:|---:|---:|---:|---:|"]
for dataset in ("wikipedia","reddit"):
    features=read(f"{dataset}_cancellation_condition_features.json")
    outcomes=read(f"{dataset}_cancellation_condition_outcomes.json")
    selected=None
    for planned,actual in zip(features["cases"],outcomes["cases"]):
        for event in planned["panel"]:
            row=actual["contexts"]["old"][str(event)]["physical"]
            if row["qualified"]:
                selected=(planned,actual,event,row); break
        if selected: break
    if selected:
        planned,actual,event,row=selected
        lines.append(f"| {dataset.capitalize()} / {actual['target_event_id']} / {event} | {planned['events'][str(event)]['focal_name']} | "
                     +" | ".join(f"{row[key]:+.5f}" for key in ("d0","dp","dc","da"))+f" | {row['total_gain']:.5f} |")
lines += ["","Here d=unmasked logit−masked logit. Indirect route effects subtract d0: ep=dp−d0, ec=dc−d0, ea=da−d0. The maximum of |dp| and |dc| exceeds |da| by the displayed gain: allowing both groups to transmit the deletion can make the measured complete effect smaller.","",
          "## Changing the neighborhood changes cancellation","",
          "Compare old and forced-new root samples at the SAME timestamp and for the SAME retained B and fixed focal packet. All other sampling remains native. This is the same-pair ordinary-admission intervention from the gate-clock study; it does not revive a temporal-specific claim.","",
          "| New query set | Queries with qualified state transition and gain change>=.01 | Released event–query pairs | Onset event–query pairs | Modulation gate |",
          "|---|---:|---:|---:|---|"]
for dataset in ("wikipedia","reddit"):
    row=fresh["datasets"][dataset]["exact_cancellation"]
    lines.append(f"| {dataset.capitalize()} | {row['modulation_contexts']}/100 | {row['released_event_contexts']} | {row['onset_event_contexts']} | {'Pass' if row['modulation_gate'] else 'Fail'} |")
lines += ["","The modulation gate required >=10 queries per dataset. Release/onset counts concern different retained readouts within queries. They are not necessarily sign reversals of B's own contribution. We do not claim a reliable policy for choosing which path to block on unseen cases.","",
          "## The fixed overlap condition","",
          "The candidate score is mean surrounding-history Jaccard overlap between the focal packet and its other physical packets, excluding B itself. Its direction was fixed positive. Packet selection uses a local one-layer deletion change norm, so the complete procedure includes local model computation; it is not a purely raw-graph-only selection rule.","",
          "Two fixed pooled-development logistic diagnostics compare four controls (path count, pair frequency, focal/complement local change budgets) with those controls plus overlap. Both use case-weighted training, L2=.01, development-only standardization,2000 gradient steps of .1, no tuning. TGAT parameters remain frozen.","",
          f"The fitted standardized overlap coefficient was {models['models']['with_overlap']['coefficients'][-1]:+.6f}. This is a fixed gate component, known before new outcomes. The planned new-query stage still independently replicates the causal effect and evaluates the frozen predictors; it does not rescue a positive-direction property with a negative coefficient.","",
          "| New set | Positive overlap-score AUROC [95% query-cluster CI] | Controls Brier | Controls+overlap Brier | Brier improvement [95% paired CI] | Fixed condition gate |",
          "|---|---:|---:|---:|---:|---|"]
for dataset in ("wikipedia","reddit"):
    row=fresh["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | {numeric(row['auc']['score'],'auc','cluster_bootstrap_95_interval')} | "
                 f"{row['baseline_brier']['mean']:.6f} | {row['with_overlap_brier']['mean']:.6f} | "
                 f"{numeric(row['brier_improvement'])} | {'Pass' if row['condition_gate'] else 'Fail'} |")
lines += ["","The condition gate required causal-existence replication, >=20 distinct eligible queries per fixed score group, positive-score AUROC>=.65 with lower CI>.50, Brier-improvement lower CI>0 and a positive fitted overlap coefficient on both datasets. A negative/inverse association cannot be renamed a successful positive hypothesis.","",
          "All new-query groups use the frozen thresholds in the classifier artifact, not a new-set median. The nested exact-summary helper also emits a descriptive current-set median under the inherited key `overlap_development_median`; that field is not used for prediction or grouping. The outer `threshold` and `group_contexts` fields describe the actual frozen test.","",
          "| New set | Low/high group query coverage | Low overlap cancellation rate [95% CI] | High overlap cancellation rate [95% CI] |",
          "|---|---:|---:|---:|"]
for dataset in ("wikipedia","reddit"):
    row=fresh["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | {row['group_contexts']['low']}/{row['group_contexts']['high']} | "
                 f"{rate(row['group_query_weighted_rates']['low'])} | {rate(row['group_query_weighted_rates']['high'])} |")
lines += ["","## Projection cancellation versus physical reuse","",
          "All eight R/K/V subsets are saved. R includes projected Query, attention residual and merger root input. K and V are two projections of the same neighbor history; opposite K/V effects alone do not establish cancellation between distinct history packets.","",
          "The physical test changes an entire packet: K and V together for a neighbor packet, or the full root-state route for a root packet. Direct top deletion of B is identical in every comparison. A single-use event cannot have a nonempty physical complement; its zero physical-cancellation rate is therefore not evidence that reuse uniquely causes the phenomenon.","",
          "| New set | Qualified physical cancellations with absolute J <=25% of isolated budget | Projection cancellation among single-physical-path readouts |",
          "|---|---:|---:|"]
for dataset in ("wikipedia","reddit"):
    row=fresh["datasets"][dataset]["exact_cancellation"]; single=row["single_physical_path_projection_cancellation"]
    lines.append(f"| {dataset.capitalize()} | {row['qualified_approximately_additive_events']}/{row['qualified_events']} | {single['qualified']}/{single['events']} |")
lines += ["","J=ea−ep−ec is exact nonlinear interaction. The25% tag is descriptive, not a replacement gate. No unique/additive causal contribution percentages are inferred.","",
          "## Integrity and scope","",
          "- Development reuses examined queries; the new100+100 query contexts/targets exclude every prior dataset selection. Same checkpoints/time frame; histories/endpoints can still overlap. This is new-query replication, not new-model, future-time or TGNN-wide generalization.",
          "- Two fixed-clock contexts use the prior all-cell-retained targeted panel, excluding A/X. This is not full historical-stream prevalence, and readout pairs can share event IDs across queries.",
          "- All focal packets, features, predictions and thresholds for BOTH new datasets were globally locked before ANY new route outcomes. The two smoke queries per dataset remain in the complete100 and repeat exactly.",
          "- Same unmasked computation within each context, all8 exact projection subsets, physical-p/complement scores, frozen/native endpoint identities, and native hooks on first3 predetermined readouts/context are checked. Empty/padded and inactive paths are tested. Numeric bounds stayed <=1e-6 for unmasked identities, <=1e-5 otherwise.",
          "- Native hooks additionally verify the first qualified readout per new qualifying query after label inspection; this extra validation does not alter any case, route, label, threshold or rate. It is explicitly post-result implementation validation.",
          "- All64 development regression checks and all67 checks before new-query execution pass. Four development and four new-query smoke cases repeat. Independent scripts audit raw effect algebra, packet identities, focal selection, exclusions, classifiers, predictions, query-cluster bootstrap, AUC via rank statistics, Brier gains, hashes/archives and global lock order.",
          "- These are conditional computational activation interventions using native unmasked/masked local states. Hybrids may be off-manifold. They do not prove a naturally reachable graph intervention, a unique necessary cause, or that historical reuse is the only source of contextual influence.",
          "- The established cancellation principle and ordinary nonlinear/contextual aggregation remain relevant prior explanations. No literature-complete, novel-law, new-explainer, temporal-specificity or SOTA claim is made. The simple positive overlap condition remains a separate falsifiable hypothesis.","",
          "| New set | Maximum numeric errors | Additional positive native validations |",
          "|---|---|---:|"]
for dataset in ("wikipedia","reddit"):
    row=fresh["datasets"][dataset]["exact_cancellation"]; val=validation["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | `{json.dumps(row['maximum_errors'],sort_keys=True)}` | {val['validated_queries']} queries; max error {val['maximum_error']:.3g} |")
lines += ["","## Artifacts","",
          "- [Frozen protocol](PREREG_TGAT_EXACT_CANCELLATION.md), [idea card](runs/tgat_exact_cancellation/idea_card.md), [variant spec](runs/tgat_exact_cancellation/variant_spec.json)",
          "- [Development analysis](results/tgat_exact_cancellation_analysis.json), [development audit](results/tgat_exact_cancellation_audit.json)",
          "- [Frozen classifiers](results/tgat_cancellation_condition_models.json), [global prediction lock](results/tgat_cancellation_condition_lock.json)",
          "- [New-query analysis](results/tgat_cancellation_condition_analysis.json), [new-query audit](results/tgat_cancellation_condition_audit.json), [additional native checks](results/tgat_cancellation_positive_validation.json)",
          "- [Exact cancellation figure](TGAT_EXACT_CANCELLATION.png), [fixed condition figure](TGAT_CANCELLATION_CONDITION.png); PDF copies have identical stems.",
          "- [Development commands](runs/tgat_exact_cancellation/command.sh), [new-query commands](runs/tgat_exact_cancellation/fresh_command.sh), [postprocessing](runs/tgat_exact_cancellation/postprocess.sh), [job accounting](runs/tgat_exact_cancellation/job_accounting.txt)",
          "- Four single-thread jobs completed:26354/26355 development2:44/3:01;26356/26357 new-query7:18/7:46 including selection and global-lock waiting. Peak RSS<=2.12GiB. No failed scientific runs, vendor edits or TGAT training; only the declared small logistic diagnostics were fitted.",
          "- Per-dataset raw plans, features, selections, source archives, eight-way/physical outcomes, native profiles, progress files, environment and Slurm logs in results/ and runs/tgat_exact_cancellation/. Earlier scientific artifacts preserved.",""]
(BASE/"TGAT_EXACT_CANCELLATION_REPORT.md").write_text("\n".join(lines))
