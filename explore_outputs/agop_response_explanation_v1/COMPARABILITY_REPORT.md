# Explanation target and evidence boundaries

The frozen model, dataset, 20 query IDs, 8-event coordinate panels, background
history, contexts and gradients are unchanged. The target has changed: describe
signed response directions and context variation, rather than optimize a subset
for prediction preservation or counterfactual change. Old deletion-fidelity
tables are not evaluation of this new explanation format.

M, mu and covariance all use the same 16 gradients. AGOP top-1 and mean-gradient
coverage use one unit direction each on the same additional 16 gradients.
Top-2 coverage is a dimension diagnostic, not a same-size comparison with top-1.
Query-bootstrap intervals are descriptive because these targets and contexts
have already been inspected.

An AGOP spectrum compresses average local sensitivity, not necessarily output
values. Signed mean responses do not satisfy an attribution-completeness claim;
they are not quantities that sum to the original native logit. Off-diagonal
entries and covariance are not causal or nonlinear interaction matrices.

Current coordinates vary event-retention probabilities in a stochastic-history
expected-logit function. They do not describe native event attributes directly.
The prototype uses the old exact output cache as an estimator, with its full
256-forward/query cost and transductive limits inherited. No speed claim.

Active-subspace directions and AGOP attributions are established neighboring
ideas. New explanatory utility would need a separately specified target such
as known temporal rules or informative model diagnostics, meaningful gradient
controls, and prospective validation. A visually appealing heatmap or stable
rank-one direction alone is not a new research contribution.
