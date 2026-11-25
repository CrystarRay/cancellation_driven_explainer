# Joint historical feature effects

Fix the query, predictor, chronological history, original event identities, retrieval choices and fitting reference. A player is one ordered address (historical event ID, raw edge-attribute column). Let x denote the observed raw-feature rows, r their references, and u_a the vector with the single nonzero entry x_a−r_a at address a. For a finite group G put u_G = Σ_{a∈G} u_a. The target Δ(G) = f(x)−f(x−u_G) has logit units. Positive Δ means the observed group raises the logit relative to its simultaneous replacement. A previously stored factual value and one native forward intervention suffice for one group. Feature replacement preserves topology, event IDs, timestamps and player identities.

## Estimation

The primary inferential unit is a query. An estimator returns a signed prediction for each group in a registered stream of requests. Calling the exact oracle once for every unique group is a zero-error baseline with a measurable cost. Caching factual histories and evaluating multiple modified rows in a batch are available to all methods. A method that consumes per-address scores must charge their generation and, for repeated groups, can reuse them. Results on unmeasured groups require independent validation. Rank and relative-error statistics near zero need explicit treatment.

For a differentiable predictor along the group segment with integrable derivative,

Δ(G) = ∫₀¹ ∇f(x−s u_G)ᵀu_G ds.

A group-specific integral would need a new gradient path for each G. Summing IG credits from the path for **all** candidate coordinates integrates through a different set of feature values. It estimates Δ(G) exactly only under additional assumptions such as additivity. The same distinction applies to summing marginal Owen or Shapley allocations. A well-computed credit is compatible with an inaccurate group estimate.

If the gradient is L-Lipschitz along a particular replacement segment, the error of the single observed gradient prediction is at most L‖u_G‖²/2. This is a conditional analytic benchmark. A frozen network with ReLU transitions may violate the assumed smoothness, and H1 does not estimate a global L.

## Selection and interaction

For selection, each method ranks eligible groups at the registered budget using information available before exact assessment. The group that maximizes an estimated effect need not minimize mean signed prediction error over all possible groups. An equal-call random search baseline and a descriptive oracle minimum/maximum require separate labels. Measuring a selected group is evaluation; using its measured effect to replace it is search.

Write f₀=f(x), f_a=f(x−u_a), and f_ab=f(x−u_a−u_b). Use the signed four-corner interaction I_ab=f₀−f_a−f_b+f_ab. The signed departure Δ({a,b})−Δ({a})−Δ({b}) equals **−I_ab**. Positive I means the sum of singleton removal effects exceeds the simultaneous removal effect. For a twice continuously differentiable predictor, I_ab is the integral of the cross-feature Hessian component along the two-address replacement rectangle with both displacement factors. This identity is game- and reference-dependent. On larger groups the departure from singleton additivity includes higher-order terms. A large departure diagnoses nonadditivity without identifying an individual GRU gate or temporal mechanism. Any additive score vector used consistently for all subsets implies zero predicted pair interaction, even if its individual coordinates contain allocations of underlying interactions.
