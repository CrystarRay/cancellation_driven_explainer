# Interpretation of the direct TGAT pilot

The direct native-autograd implementation is functional. At all-one message
gates, predictions match native TGAT exactly for all 20 queries. Event mapping
matches an independent recursive trace. All directional checks pass (one
requires both smaller finite-difference steps), and 3365 native evaluation
histories replay with zero difference. No query was dropped or method tuned.

For the common singleton-removal ranking task, average query Spearman is
0.837 for AGOP diagonal, 0.830 for rank-2 activity, 0.815 for ordinary gradient,
0.812 for mean gradient, 0.702 for gate-path IG, 0.566 for summed attention,
0.415 for recency and approximately zero for random.

The fixed primary candidate, rank-2 activity, improves over ordinary gradient
by 0.0145 (paired development interval 0.0054–0.0246), but trails the diagonal
by 0.0080 (interval −0.0128 to −0.0035). It therefore fails the predefined
requirement to improve on both. Diagonal performance is useful descriptive
evidence for averaged squared-gradient salience; it is not evidence of a new
benefit from off-diagonal structure. Do not promote the diagonal into a newly
selected confirmatory winner on these same queries.

Native joint-removal curves yield a different ordering. Recency causes the
largest mean absolute changes at all three removed fractions. AGOP's stronger
singleton rankings do not translate into the strongest joint explanations in
this pilot, consistent with the distinction between local salience and jointly
removing signed/context-dependent effects. This does not identify a unique
cause of the discrepancy.

Compute differs materially. AGOP and the context-mean control share 16
backward passes/query, whereas ordinary gradient uses one and IG uses 64.
Measured gradient totals are approximately 0.35 seconds ordinary, 5.07 seconds
shared AGOP/mean, and 20.14 seconds IG across all queries. No matched-runtime
superiority is established. IG's mean absolute completeness residual is 0.0133
logit, with a specified zero-message baseline rather than an empty graph.

The next justified claim is implementation feasibility and a small development
signal for averaged-gradient event salience. Fresh-target confirmation,
budget-matched gradient controls and official temporal-explainer connectors
would be needed before a broader method claim. No such expansion was run here.
