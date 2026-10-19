"""Render matched-organization results without selecting favorable examples."""
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
RESULTS = BASE / "results"
analysis = json.loads((RESULTS / "tgat_organization_match_analysis.json").read_text())
audit = json.loads((RESULTS / "tgat_organization_match_audit.json").read_text())


def ci(record):
    if record.get("count", 1) == 0:
        return "N/A"
    low, high = record["median_bootstrap_95_interval"]
    return f"{record['median']:.5f} [{low:.5f}, {high:.5f}]"


organization = analysis["replicated_organization_candidate"]
amplification = analysis["replicated_amplification_candidate"]
lines = ["# TGAT: historical organization at matched replacement magnitude", "",
         "2026-10-14. Controlled activation-level mechanism follow-up on the two original frozen TGAT checkpoints.", "",
         ("**The magnitude-matched organization-sensitivity gate passes on both datasets.**" if organization else
          "**The magnitude-matched organization-sensitivity gate does not pass on both datasets.**"),
         ("The paired full-versus-frozen comparison also passes the cross-layer amplification gate." if amplification else
          "The paired full-versus-frozen comparison does not establish replicated cross-layer amplification at the predeclared gate."), "",
         "Both matched sets show a detectable organization response, but median effects are below the predeclared .01 logit/readout threshold. The paired full-minus-frozen size increments have positive bootstrap lower bounds but are below the .005 amplification threshold. Importantly, similar total sizes do not mean similar event-level patterns: the full-minus-frozen raw interaction vectors differ substantially. This preserves a path-modulation observation without converting it into an amplification claim.", "",
         "## Question and intervention", "",
         "Does changing the binding between historical events and their encoded lags change the crossing response when scalar replacement magnitude is comparable? Only the incoming event's lower-layer attention packet is manipulated. Its event content, lag multiset, valid history size, current edge feature and root-level lag remain fixed. This is synthetic activation rebinding at one branch, not a globally consistent graph timestamp intervention.", "",
         "For each of the preceding prediction experiment's 100 contexts per dataset, up to 64 deterministic candidate permutations are evaluated using baseline input geometry. They must preserve the full Value-gap norm, attention-weighted Value-gap norm, and Key-gap norm to within 2%, while changing the weighted Value vector by at least 5%. The qualifying permutation with greatest direction change is chosen without deletion outcomes or prediction differences. This is an input-selected intervention, not natural-history or random-permutation prevalence.", "",
         "All selections and readout panels are locked before the new behavioral results. These targets were already examined in the previous prediction test, so this is exploratory follow-up, not untouched confirmation.", "",
         "## Feasibility and retained-event panel", "",
         "| Dataset | Screened | Matched | Maximum scalar norm mismatch | Median direction change | Safe retained-root panel size |",
         "|---|---:|---:|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    row = audit["datasets"][dataset]
    lo, hi = row["panel_size_range"]
    lines.append(f"| {dataset.capitalize()} | 100 | {row['eligible']} | {100 * row['maximum_norm_mismatch']:.3f}% | "
                 f"{row['median_gap_direction_change']:.4f} | {lo}–{hi} |")
lines += ["", "Direction change is the Euclidean distance between unit weighted-Value-gap vectors. The 5% eligibility condition uses the unnormalized vector change relative to the original gap norm. All three norm calipers are rechecked under native application at both inside time points.", "",
          "The same readout event IDs are retained in the two root windows across crossing, excluding the boundary pair and every event in the incoming/departing lower packets. At least three readouts are required. Every deletion uses mask-after-K/no-backfill, and the treated packet must stay unchanged under that deletion. This safe retained-root panel is narrower than the preceding full-receptive-field nonboundary prediction panel.", "",
          "## Crossing × organization interaction", "",
          "For each readout event, measure deletion effect = baseline logit − masked logit. Subtract the original crossing change from the rebound crossing change to obtain a **signed raw interaction vector**. Calculate the same interaction for each equal-amplitude noncrossing time control.", "",
          "The effect size below is mean absolute crossing interaction minus the larger mean absolute time-control interaction. Units are logit per readout event. Absolute size is two-sided sensitivity, not positive synergy, an importance percentage, or a claim that rebinding consistently strengthens crossing.", "",
          "| Dataset | Full TGAT effect, median [95% CI] | Cases > .01 | Frozen-message effect, median [95% CI] | Paired full − frozen, median [95% CI] |",
          "|---|---:|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | {ci(row['full'])} | {row['full_effect_gt_01_count']}/{row['case_count']} | "
                 f"{ci(row['frozen'])} | {ci(row['full_minus_frozen'])} |")
lines += ["", "The organization gate required >=30 matched cases, median full effect >=.01, positive 95% lower bound and >=60% cases above .01 on both datasets. The additional amplification gate required paired median full−frozen >=.005 with positive lower bound on both. These fixed continuation gates are not universal thresholds.", "",
          "## What the frozen-message comparator means", "",
          "For every condition and organization, save both top-root inputs and replay the original trained top attention, LayerNorm, mergers and decoder. At baseline this reconstructs native TGAT. During deletions, freeze every lower-layer representation and root historical state; only mask the deleted event at the top roots. Attention renormalization, changed message directions and downstream nonlinearities remain. Recursive deletion propagation is removed.", "",
          "This is a within-checkpoint computational comparator, not a separately trained one-layer architecture. Equal scalar norm is not equal vector content, and matching all downstream inputs would yield the same computation. The comparator helps assess how much sensitivity ordinary upper aggregation can reproduce; it does not isolate a unique natural causal pathway.", "",
          "| Dataset | Full effect > frozen count | Median absolute crossing interaction residual, full − frozen | Organization gate | Amplification gate |",
          "|---|---:|---:|---|---|"]
for dataset in ("wikipedia", "reddit"):
    row = analysis["datasets"][dataset]
    residual = audit["datasets"][dataset]["median_residual_crossing_interaction_mean_abs"]
    lines.append(f"| {dataset.capitalize()} | {row['full_greater_than_frozen_count']}/{row['case_count']} | "
                 f"{residual:.5f} | {'Pass' if row['organization_gate'] else 'Fail'} | "
                 f"{'Pass' if row['cross_layer_amplification_gate'] else 'Fail'} |")
lines += ["", "A nonzero residual vector demonstrates a difference in this comparator, even if full effect sizes are not consistently larger. It cannot be renamed amplification when the paired gate fails.", "",
          "The residual vector also has its own time controls. The following descriptive summary subtracts their maximum norm before taking the across-case median; it is not a replacement for either primary gate.", "",
          "| Dataset | Residual crossing norm median | Residual inside-control norm median | Control-adjusted residual, median [95% CI] |",
          "|---|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    row = audit["datasets"][dataset]
    lines.append(f"| {dataset.capitalize()} | {row['residual_interaction_norms']['crossing']['median']:.5f} | "
                 f"{row['residual_interaction_norms']['inside_control']['median']:.5f} | {ci(row['control_adjusted_residual'])} |")
lines += ["", "The outside-control residual is identically zero because the organization intervention is inactive there. A residual beyond time controls supports computational path modulation in this matched subset. It does not identify a unique historical property, establish amplification, or demonstrate a natural-history law.", "",
          "## Descriptive change in normalized crossing strength", "",
          "The following NL1 contrasts summarize profile-distance changes. They are not the raw factorial interaction above, and medians must not be combined as contributions.", "",
          "| Dataset | Original NL1 crossing excess median | Rebound NL1 crossing excess median | Rebound − original: >.01 / <−.01 / within .01 |",
          "|---|---:|---:|---:|"]
for dataset in ("wikipedia", "reddit"):
    cases = json.loads((RESULTS / f"{dataset}_organization_match_full.json").read_text())["cases"]
    original = np.array([row["full_metrics"]["organizations"]["original"]["nl1_excess"] for row in cases])
    rebound = np.array([row["full_metrics"]["organizations"]["rebound"]["nl1_excess"] for row in cases])
    difference = rebound - original
    lines.append(f"| {dataset.capitalize()} | {np.median(original):.5f} | {np.median(rebound):.5f} | "
                 f"{int(sum(difference > .01))} / {int(sum(difference < -.01))} / "
                 f"{int(sum(np.abs(difference) <= .01))} |")
lines += ["", "No signed increase/decrease rule was predicted in advance. These counts describe this intervention, not prospective classification or a demonstrated natural suppression/activation law.", "",
          "## Nulls, checks, and exclusions", ""]
for dataset in ("wikipedia", "reddit"):
    source = json.loads((RESULTS / f"{dataset}_organization_match_selection.json").read_text())
    reasons = {}
    for row in source["cases"]:
        if not row["eligible"]:
            reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    row = analysis["datasets"][dataset]
    lines.append(f"- {dataset.capitalize()} exclusions: `{json.dumps(reasons, sort_keys=True)}`.")
    lines.append(f"- {dataset.capitalize()} maximum joint-permutation-null effect: {row['joint_null_maximum_effect']:.3g}; "
                 f"maximum per-case validity errors: `{json.dumps(row['maximum_errors'], sort_keys=True)}`.")
lines += ["- Jointly permuting event content, time and mask preserves unordered pairs. The additional inverse-content permutation contains the same pairs as the time-only rebinding; baseline and deleted-condition equivalence are checked within 1e-5.",
          "- Native recorder and frozen baseline reconstruction are checked within 1e-6. All untouched top inputs remain identical; safe lower packets, joint/inverse equivalence and selected-state reapplication use the fixed 1e-5 float32 bound.",
          "- All 45 regression checks passed, including self-patch/outside-gate inactivity, native/replay reconstruction, binding-preserving null, inverse-pair equivalence, padding preservation, scalar-norm versus vector-direction distinction and signed interaction arithmetic.",
          "- Successful Slurm 26008: COMPLETED, exit 0, elapsed 6:34, one compute thread, peak batch RSS about 2.02 GiB, no GPU or model training. Initial failed preparation took 20 seconds; total compute remained within the declared hour.",
          "- Two eligible smoke cases per dataset exactly repeat in the complete runs. Independent arithmetic audit recomputes matching metrics, deterministic selection, readout panels, raw interactions, NL1 contrasts, bootstrap intervals, gates, lock ordering, and source/input/archive hashes.",
          "- Initial job 26007 stopped before any behavioral output because NumPy event IDs were not JSON serializable. Converting IDs to Python integers fixed serialization; matching rules and thresholds were unchanged. Failed logs/source archive are retained under `runs/tgat_organization_match/failed-26007/`.", "",
          "## Limits and next inference", "",
          "The manipulated edge–lag pairing is an activation-level counterfactual at one branch. Two-percent norm matching is approximate and leaves message direction and attention matching free. The matched subset is input-selected; results do not estimate natural prevalence. Root-event readouts are safe and retained, but do not cover the entire historical dependency panel. One checkpoint per dataset and previously examined query contexts limit generalization; case-bootstrap intervals are descriptive because histories/endpoints can overlap.", "",
          "This experiment can establish organization sensitivity under the stated computational intervention. A distinct temporal mechanism would require a concrete historical property that predicts direction, an intervention that triggers or suppresses it under stronger generic-replacement controls, and a new-case test. Neither a positive interaction norm nor a failed amplification gate establishes or refutes that broader hypothesis.", "",
          "## Artifacts", "",
          "- [Frozen protocol](PREREG_TGAT_ORGANIZATION_MATCH.md)",
          "- [Selection lock](results/tgat_organization_match_lock.json)",
          "- [Analysis](results/tgat_organization_match_analysis.json), [independent audit](results/tgat_organization_match_audit.json)",
          "- [All matched-case full/frozen scatter](TGAT_ORGANIZATION_MATCH.png), [PDF](TGAT_ORGANIZATION_MATCH.pdf)",
          "- [Commands](runs/tgat_organization_match/command.sh), [audit source](runs/tgat_organization_match/audit.py)",
          "- Per-dataset `results/*_organization_match_{selection,smoke2,full}.json`; selection files include exact source archives and source/config/asset hashes. Raw full/frozen deletion effects and signed interactions are retained.", ""]
(BASE / "TGAT_ORGANIZATION_MATCH_REPORT.md").write_text("\n".join(lines))
