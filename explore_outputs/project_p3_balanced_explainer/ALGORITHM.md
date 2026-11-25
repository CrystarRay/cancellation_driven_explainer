# Native joint-residual exchange

Define K as factual minus kept logits and R as factual minus removed logits over three fitting references. Score a set by mean(abs(K)) + max(0, τ − min(sR)). For a swap dropping i and adding j, let d = credit[j] − credit[i] per reference. Forecast K−d and R+d using the current native measurements as anchors. The result is the visited set with the lowest measured loss.

Compute one factual gradient and three all-replaced logits.
    Form a greedy retention start and an absolute-gradient start.
    Evaluate distinct starts under both keep and remove.
    Repeat twice:
        Rank the incumbent's one-for-one exchanges by forecast loss.
        Replay up to two previously unvisited masks under both interventions.
        Select the incumbent from the entire measured archive.
    Lock selected original addresses and signed fitting-mean credits.
    Reevaluate the locked set on the panel and eight unseen references.

At n candidates, k selected addresses, b references and r rounds, there are M = k(n−k) exchanges per round. Proposal work is O(r[bM + M log M]) and working proposal memory O(bM), in addition to native replay, gradients and initialization. The online bound is one differentiated factual world plus three all-replaced worlds plus at most 36 candidate worlds, then 22 independent verification worlds. There is no global optimality guarantee. [Implementation](source/solver3.py)
