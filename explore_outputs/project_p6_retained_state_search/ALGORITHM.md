# The executable P6 selection rule

The frozen method runs the all-replaced history separately for each of the fitting mean and two empirical donors. The same batched native call yields the three logits and their three input derivatives. For reference b define c[b,i] = grad_i f(x_b(empty)) times (x_i−b_i), and t[b] = y−f(x_b(empty)). Start at the k largest absolute fitting-mean credits. Apply at most 12 surrogate one-swaps to reduce the maximum absolute linear residual over the three references. The final native objective averages absolute residuals. Every measured candidate competes under that mean objective.

```text
Compute three native empty-keep logits and raw-input gradients in one backward call
Form signed per-reference slopes and the three measured target displacements
Initialize k coordinates by signed linear balancing, then measure the retained logits
Repeat twice:
    Anchor a separate signed residual at each of the three measured retained logits
    Rank one-for-one swaps by predicted mean absolute residual
    Form disjoint two-for-two moves from the bounded one-swap shortlist
    Measure the two best previously untested proposed sets on the three references
    Keep the measured set with the smallest panel mean error
Return exactly k addresses and fitting-mean local credits
Verify keep and remove separately on the panel and eight withheld references
```

Three derivative worlds + three initial keep worlds + twelve exchange worlds = 18 selection worlds. Verification adds 22 worlds, for 40 per standalone answer. Both single and double exchanges preserve cardinality. Float64 TGN and native float32 TGAT use their original graph computations. [Selector](source/search6.py) · [Callable](source/explainer6.py) · [Frozen configuration](locks/freeze.json)
