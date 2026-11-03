# What these adapted pilot results support

The primary keep-4 budget favors AGOP rank8 in mean probability difference
(0.00147849), followed by signed mean-gradient joint (0.00174351), native
singleton top-k (0.00215992), and several other internal controls. The external
KL-search adaptation scores0.00359635; TempME-adapted0.02059222;
MemExplainer-adapted0.02212100; original-reward TGNNExplainer0.05654143.

This is not a sweep across budgets. At keep-2, KL-search scores0.00796632,
compared with AGOP0.03234101 (AGOP wins/ties/loses1/6/13). At keep-6,
KL-search scores0.0000135336 versus AGOP0.0000206825;19 queries tie and the
remaining one favors search. At keep-4, AGOP versus KL-search is7/9/4.

The stricter keep-2 result is consistent with the earlier exact-combined-state
diagnosis: adding singleton memory/context changes is a weak approximation
when many events disappear together. The present comparison alone does not
prove that this is the cause. Improving joint-state prediction or using AGOP
to guide a bounded native search are plausible next experiments, not results
already established here.

Full AGOP still ties rank8 exactly at keep-4. Signed mean-gradient joint is
still close, with the original2 wins and18 ties. This run therefore does not
establish a strong full-geometry advantage over a simple gradient selector.

Treat the external-method ranking cautiously. MemExplainer needed substantive
architecture and finite-mask attribution adaptations. TempME had only128
training pairs, one seed, and mean motif coverage3.45/8 candidates. Its train
and validation losses fluctuated and its training budget does not qualify as
a converged full-data baseline. The eight-event panel includes events outside
the direct query trace, which can favor memory-aware scoring over motif/readout
methods. TGNNExplainer's original signed reward is not probability-preservation;
the KL control demonstrates that objective alignment materially changes the
result. Native search queries many more joint subsets than AGOP.

All conclusions are conditional on the fixed memory prefix and noncandidate
history. This is one previously explored20-query cohort with five anchors, not
a whole-history explanation benchmark or evidence of state-of-the-art quality.
