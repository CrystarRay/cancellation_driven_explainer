# MemExplainer host adaptation, before attribution outcomes

The original imported MemExplainer forward failed the frozen-model parity
check (errors 0.68--1.36 logits on the first three fixtures). The architectures
differ: source residual across layers, recursive neighbor cutoff times,
padding mask/head layout, and forced float64 attention/decoder calculations.
The failed import and parity outputs are preserved.

Adapt the computation graph to the fixed host, while reusing official GRU LRP,
attention LRP, merge/decoder LRP, memory backtracking, normalization, and the KL
subset objective. This is MemExplainer-adapted, not an official reproduction.

- Native float32 forward values and original mask/head convention throughout.
  Native source residual uses raw node+memory; neighbor recursion uses edge time.
  Align sampled neighbors to the left (host pads on the right); the upstream
  MemExplainer finder uses the opposite padding alignment.
- Evaluate official merge ratios in double and project onto native outputs.
  The attention attribution forward is changed to use native baddbmm masked
  scores. The upstream attention attn_mask branch references an uninitialized
  variable; replace that branch through a narrowly recorded adapter.
- Use float64 contribution ratios; compute masked attention scores with native
  float32 baddbmm, then normalize the q/k product allocation by the unmasked
  dot product. The finite padding offset is fixed, rather than an attributable
  q/k input. This additional LRP rule is specific to this adaptation. Leaving
  the finite offset in that denominator lost contribution conservation; the
  failed attempt is retained under mem_attempt3. Do not describe this variant
  as untouched official MemExplainer.
- Record memory LRP at the original 200-event boundaries. Backtracking keys
  are batch indices, so a child cannot read a same-batch update absent from
  the native message. All messages in a batch read the same prior state.
  LRP records are chunked for memory use; native state updates still use the
  complete original batch, preserving the native GEMM shape and exact state.
- Backtrack depth5, no pruning. Preserve official normalization. Aggregate
  memory relevance at each actual node before backtracking; do not assign
  a deeper neighbor's memory to its first-hop ancestor.
- Freeze nonpanel attribution/background residual; KL of original logit vs
  original logit minus omitted candidate attribution; exact enumeration at
  each budget. No native subset outcomes are used in this selection.

Require full-state parity and all20 full-logit parity at tolerance1e-4. Report
attribution conservation error and nonfinite failures. Final selection fidelity
is always evaluated with the unchanged native host, independent of the adapter.
