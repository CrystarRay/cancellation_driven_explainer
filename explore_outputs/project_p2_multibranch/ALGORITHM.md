# Frozen historical feature explainer

1. Resolve the query and its three structural donor events. Trace their raw rows through all affected chronological GRU updates and both attention layers on Wikipedia, or through the two native attention layers on Reddit.
2. Compute the factual logit y and historical gradient g. For reference b and address i, form cᵦᵢ = gᵢ(xᵢ−bᵢ). Evaluate the three all-replaced logits.
3. Initialize one mask using the largest fitting-mean absolute credits. Obtain the second by signed-surrogate descent from the first, with a deterministic distinct fallback. Each contains exactly k addresses.
4. Verify both masks on all three references. Keep the one with lower **mean** absolute retained error, breaking ties deterministically.
5. For up to two rounds, stop early if the worst incumbent residual is below 0.001 Wikipedia or 0.003 Reddit. If the factual linear surrogate disagrees with the measured residual by more than half its maximum magnitude, differentiate the three current retained worlds. Otherwise reuse the factual slope.
6. For every possible single drop and add, forecast the three new residuals around the measured incumbent. Propose two distinct unseen exchanges with smallest mean forecast error. Verify both, keep the best measured mask and continue.
7. Lock the selected identities. Independently replay both keep and remove masks for all three optimization and, when requested, eight disjoint evaluation references. Return factual values, reference values, signed factual-gradient estimates, exact joint effects, call counts, runtime and proposal history.

The callable accepts a registered query ID, or a compatible explicit native history manifest. Within each step the immutable event IDs resolve repeated uses of the same raw edge field. The ordinary API executes exactly the frozen configuration; exploration-only mechanisms are disabled. No learned explainer model is required. [Callable](source/explainer_p2.py) · [Version lock](locks/freeze.json)
