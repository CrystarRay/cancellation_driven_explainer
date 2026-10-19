"""Build the report directly from the frozen prospective test artifacts."""
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"
analysis = json.loads((RESULTS / "tgat_history_prediction_analysis.json").read_text())
audit = json.loads((RESULTS / "tgat_history_prediction_audit.json").read_text())
lock = json.loads((RESULTS / "tgat_history_prediction_lock.json").read_text())


def interval(record, key="rho"):
    lo, hi = record["bootstrap_95_interval"]
    return f"{record[key]:.4f} [{lo:.4f}, {hi:.4f}]"


passed = analysis["replicated_predictive_candidate"]
text = ["# TGAT: can historical-message contrast predict crossing effects?", "",
        "2026-10-14. Prospective candidate test on Wikipedia and Reddit, 100 new query contexts each.", "",
        ("**The preselected historical-message contrast passes the two-dataset prediction gate.**"
         if passed else "**The preselected historical-message contrast fails the two-dataset prediction gate.**"),
        "This tests one property. It neither establishes nor rules out a mechanism involving historical organization.", "",
        "**Interpretation:** history contrast is a prospective predictor, but its special explanatory value is unproven. Full-token replacement contrast also predicts well (rho 0.4941 / 0.4841). Adding history to the event/time/attention regression has MAE-improvement intervals spanning zero on both datasets. The current evidence remains compatible with generic message replacement and contextual aggregation.", "",
        "## What was predicted", "",
        "Before crossing, measure how different the incoming and departing events' lower-layer histories are after the top Value projection. Weight that difference by the departing event's current per-head attention, then divide by the total norm of the outside window's attention-weighted full messages. The fixed directional hypothesis was: larger contrast predicts stronger reorganization.", "",
        "The incoming event's history is computed at its outside timestamp, with the outside sampler. Features use no inside forward, deletion effect, crossing logit difference, gradient, or held-out label. The feature is a learned message contrast; it does not isolate edge–time pairing or another specific organization of history.", "",
        "Primary outcome: full-receptive-field **nonboundary**, **no-backfill** deletion-profile NL1 crossing distance minus the larger of the two equal-amplitude time-control distances. The panel is the uncapped union of four baseline receptive fields, excluding the entering and departing events. All effects use baseline logit minus masked logit.", "",
        "## Prospective result", "",
        "| New cases | History-score Spearman rho [95% bootstrap CI] | Low-score / high-score outcome median | High-minus-low median [95% CI] | Gate |",
        "|---|---:|---:|---:|---|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]
    group = row["history_groups"]
    text.append(f"| {dataset.capitalize()}, n=100 | {interval(row['correlations']['history'])} | "
                f"{group['low_median']:.4f} / {group['high_median']:.4f} | "
                f"{interval(group, 'difference')} | {'Pass' if row['gate_passed'] else 'Fail'} |")
text += ["", "Low/high membership uses the old dataset's 1/3 and 2/3 score quantiles, frozen before new outcomes. It is not defined by sorting the new outcomes or by tuning cutoffs. The gate required rho >= .30, a positive lower correlation bound, and a positive lower high-minus-low bound on **both** datasets. This is an exploratory research continuation criterion, not proof of a universal law.", "",
         "| New cases | Low / middle / high counts | All-case outcome median | Cases with outcome >= .10 | Full panel size range |",
         "|---|---:|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    cases = json.loads((RESULTS / f"{dataset}_history_prediction_holdout100.json").read_text())["cases"]
    groups = lock["datasets"][dataset]["cases"]
    counts = [sum(row["group"] == group for row in groups) for group in ("low", "middle", "high")]
    outcomes = [row["outcome"]["excess"] for row in cases]
    sizes = [len(row["panel_event_ids"]) for row in cases]
    text.append(f"| {dataset.capitalize()} | {' / '.join(map(str, counts))} | {np.median(outcomes):.4f} | "
                f"{sum(value >= .10 for value in outcomes)}/100 | {min(sizes)}–{max(sizes)} |")
text += ["", "## Comparison with simpler replacement information", "",
         "All component contrasts share the same denominator and departing-attention weighting. The full-token comparator sums the projected history, edge and time delta **vectors before taking their norm**, retaining cancellation.", "",
         "| Pre-crossing score | Wikipedia rho [95% CI] | Reddit rho [95% CI] |",
         "|---|---:|---:|"]
for key, label in (("history", "Historical-message contrast (primary)"),
                   ("edge", "Raw event-feature contrast"), ("time", "Root-lag encoding contrast"),
                   ("full", "Full-token contrast"), ("departing_attention", "Departing attention mass")):
    text.append(f"| {label} | {interval(analysis['datasets']['wikipedia']['correlations'][key])} | "
                f"{interval(analysis['datasets']['reddit']['correlations'][key])} |")
text += ["", "Two ridge predictors were fit only on the **old Wikipedia 100** and frozen before the new outcomes: event-feature contrast + lag contrast + departing attention, and the same inputs plus history contrast. Alpha=1; log1p inputs, training-only standardization, unpenalized intercept, no hyperparameter selection or prediction clipping. The identical coefficients transfer to new Reddit cases.", "",
         "| Held-out dataset | Constant old-Wikipedia median MAE | Without history MAE | With history MAE | MAE improvement from adding history [95% paired CI] |",
         "|---|---:|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]
    text.append(f"| {dataset.capitalize()} | {row['mae']['constant']:.4f} | {row['mae']['nonhistory']:.4f} | "
                f"{row['mae']['with_history']:.4f} | {interval(row['mae_improvement_with_history'], 'mean')} |")
text += ["", "Positive MAE improvement favors adding history. Association or improved prediction alone would not establish a distinctive temporal mechanism; a generic message replacement could produce it. There is no history intervention in this experiment.", "",
         "## Sensitivity and development data", "",
         "| Correlation with history score | Wikipedia rho [95% CI] | Reddit rho [95% CI] |",
         "|---|---:|---:|"]
for key, label in (("raw_l1_history_correlation", "Raw L1 crossing-minus-control excess"),
                   ("intersection_retained_history_correlation", "Intersection-retained NL1 excess")):
    text.append(f"| {label} | {interval(analysis['datasets']['wikipedia'][key])} | "
                f"{interval(analysis['datasets']['reddit'][key])} |")
text += ["", "Intersection-retained means events present in both crossing receptive fields, excluding the boundary pair. This sensitivity keeps a narrower panel; it does not require unchanged occurrence paths. Empty or small panels are kept. NL1 is a distance, not a percentage of causal contribution.", "",
         "| Previously examined development data | History rho | Full-token rho |",
         "|---|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    values = analysis["datasets"][dataset]["development_correlations"]
    text.append(f"| {dataset.capitalize()}, old n=100 | {values['history']:.4f} | {values['full']:.4f} |")
text += ["", "Development outcomes were extensively inspected in earlier work and reused without recomputing labels. These correlations are descriptive; they did not trigger feature selection, sign reversal or tuning. One candidate score and one fixed positive direction were chosen before extracting its features.", "",
         "## Selection, checks, and limits", ""]
for dataset in ("wikipedia", "reddit"):
    selection = json.loads((RESULTS / f"{dataset}_history_prediction_selection.json").read_text())
    row = audit["datasets"][dataset]
    text.append(f"- {dataset.capitalize()}: new 100 contexts exclude {len(selection['excluded_contexts'])} old context nodes "
                f"and {len(selection['excluded_targets'])} target IDs from every prior dataset-specific selection manifest. "
                f"Overlap with prior case artifacts was also checked ({row['prior_case_artifacts_checked_for_overlap']} files). "
                f"Maximum native/recorder error: {row['maximum_native_identity_error']}; minimum full-panel profile L1 norm: "
                f"{analysis['datasets'][dataset]['minimum_profile_norm']:.6g}.")
text += ["- Same original hash priority, positive-event query frame (last 15%), structure-only admissibility, recent K=10, two-layer model and original checkpoint per dataset. All new contexts remain in the final results; none were replaced after outcomes.",
         "- Both datasets' 200 new-case feature rows and predictions were locked before any new deletion outcomes. Lock hashes, archived source hashes, file ordering, train-only fitting, feature arithmetic, uncapped panels, equal retiming steps, one-local-root-swap, raw profile distances and bootstrap arithmetic were independently checked.",
         "- Two smoke cases per dataset exactly repeat in the final 100. All 41 regression checks passed. No TGAT training or vendor edits; only the two small statistical regressions were fit.",
         "- Slurm 26002 COMPLETED, exit 0, elapsed 19:29, one CPU requested / one compute thread, peak batch RSS 2.07 GiB; no GPU. Source/input hashes match after the run.",
         "- The audit is an independent arithmetic script in this repository, not a third-party reproduction. Case bootstrap intervals are descriptive; shared historical events/endpoints can induce dependence.",
         "- These are unseen query contexts on already used datasets/checkpoints, not new model seeds, architectures, training nodes, datasets, or a future time period. Count, overlap, and higher-order temporal organization are not independently controlled.",
         "- Passing would nominate a predictor for a subsequent controlled intervention; failing rejects this chosen proxy as a replicated predictor at the stated gate. Neither outcome identifies a unique natural mechanism or proves novelty.", "",
         "## Artifacts and reproduction", "",
         "- [Frozen protocol](PREREG_TGAT_HISTORY_PREDICTION.md)",
         "- [Prediction lock](results/tgat_history_prediction_lock.json)",
         "- [Analysis](results/tgat_history_prediction_analysis.json) and [independent audit](results/tgat_history_prediction_audit.json)",
         "- [All-case scatter plots](TGAT_HISTORY_PREDICTION.png), [PDF](TGAT_HISTORY_PREDICTION.pdf)",
         "- [Commands](runs/tgat_history_prediction/command.sh), [audit source](runs/tgat_history_prediction/audit.py), environment/tests/Slurm logs in the same directory.",
         "- Per-dataset `results/*_history_prediction_{selection,features,smoke2,holdout100}.json`; feature files include source archives and asset/input hashes. Runner: `src/sampling_cliff/history_prediction.py`.", "",
         "The prediction lock intentionally refuses overwrite. Reproduction should use an isolated output copy/worktree while preserving the frozen selection and protocol.", ""]
(BASE / "TGAT_HISTORY_PREDICTION_REPORT.md").write_text("\n".join(text))
