# Independent AGOP versus native MemExplainer

The user requested an independent AGOP explainer compared with the original MemExplainer attribution pipeline, not an extension of MemExplainer. Prior host-adapted results are exploratory and will not be relabeled as native results.

1. Preserve the pinned official MemExplainer source and its topology/LRP/memory-backtracking rules. Train its native Wikipedia model using the published repository configuration because no compatible native checkpoint was found locally.
2. Qualify original prediction/attribution forward agreement before comparing explanations. Record failures without changing the original attribution rules to make them pass.
3. Run independent memory-AGOP and mean-gradient selectors on the same frozen native model, predictions, candidate events, and event-count budgets. Document the shared evaluation protocol and any solver/backend substitutions before reading comparative fidelity outcomes.
4. Check native memory replay and neighbor filtering semantics explicitly. Keep official evaluation and any stricter shared intervention evaluation distinguishable.
5. Save selectors before outcome evaluation, report paired results, computational cost and all limitations. Existing experiments and source repositories remain unchanged.

This directory contains a new comparison run. Training follows the official configuration, including its 100 training batches per epoch; it is not asserted to reproduce the paper's full training protocol. Detailed evaluation settings will be frozen after source/forward qualification and before comparison outcomes.
