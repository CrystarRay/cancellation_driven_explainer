# One candidate: signed alignment of historical paths

Anchor: 54b6353 on exp/sampling-cliff-pilot plus archived current-source runs.
Scope: original TGAT Wikipedia/Reddit checkpoints, K=10, two layers, no training.

Repo-local support: native `AttnModel.forward` concatenates lower history into
both Key and Value, and feeds the root lower state into Query, residual and
merger. The previous organization-match study found full/frozen eventwise
interaction-vector residuals beyond time controls, despite modest amplitude
increments. Sources: vendored tgat/module.py, organization_match.py and
TGAT_ORGANIZATION_MATCH_REPORT.md. No literature-complete or novelty assertion.

Candidate: the signed sum of lower-history path contributions forecasts which
retained events gain positive/negative predictive influence across admission.
At a comparable absolute contribution budget, aligned contributions can
reinforce while opposed ones cancel. Jacobian-weighted local changes provide
an explicit approximation, with Value-only/no-Value and scrambled-direction
controls. This is established calculus applied as a falsifiable mechanistic
forecast, not a proposed novel model or explainer.

Expected value: prospective event-level direction and targeted rebinding
interventions, rather than another observation that a hidden-state patch works.
Failure risks: large nonlinear steps; incomplete/biased shared-history coverage;
unreliable local linearization; generic aggregation already sufficient; few
norm-matched predicted reversals. All have explicit coverage/failure records.

Gate before implementation: native two-layer factorization, event-ID-coherent
lag reassignment, empty-window padding, route derivatives and no-full-deletion
feature leakage must pass tests. Main job budget: one thread, 60 minutes. A
failure ends this candidate without tuning definitions on holdout labels.
