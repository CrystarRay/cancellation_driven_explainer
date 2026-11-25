# Frozen explainer for original historical features

The immutable policy takes a qualified native query and enrollment. The signed estimate for each returned original (event, coordinate) is its full factual derivative times factual value minus fitting mean. Finite native removal and retention are computed separately for the entire set.

## Pseudocode

g = historical_gradient(factual_history, query)
    c[b,i] = g[i] * (x[i] - fitting_reference[b,i])
    S = top_k(root_mean_square(c[:,i]))
    repeat at most ten times: take the best improving one-for-one swap
        for mean absolute omitted linear contribution across 25 fitting rows
    candidates = unique(S, top_k(abs(c[mean_reference])))
    measure every candidate with native keep on the three common references
    repeat twice:
        generate unseen one-for-one swaps around the lowest measured error
        score each with the measured residual plus removed minus added contribution
        measure the two best proposals using native keep; retain the best seen set
    independently measure native keep and remove on all evaluation references
    return k original feature addresses, signed estimates, logits, costs and trace

With d eligible coordinates, k retained, B=25 fitting rows and R=3 selection references, a bank pass costs O(B k(d−k)). Two native exchange rounds cost O(R k(d−k) log(k(d−k))) each including sorting. The largest temporary score array scales as O(B k(d−k)). A single full backward and up to 18 additional forward worlds serve selection. Main verification adds 22 forward worlds. Native model setup, graph traversal and their memory remain model- and history-dependent. [Callable API](source/explainer4.py) · [Swap implementation](source/search4.py) · [Freeze manifest](locks/freeze.json)

[figures/02_architecture.png](figures/02_architecture.png)
