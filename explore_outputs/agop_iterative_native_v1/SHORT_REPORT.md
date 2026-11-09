# Iterative AGOP versus MemExplainer

Iterative AGOP improved explanation fidelity over MemExplainer and random8 in
this 20-target pilot. The experiment does not yet establish that recomputing
AGOP is better than keeping the initial gradients fixed.

We compute the target link's **pre-sigmoid logit gradient with respect to
pre-encoder features**. AGOP is the average gradient outer product,
`M = mean_c(g_c g_c^T)`, represented by its full gradient factors. The TGN
checkpoint stays fixed; no model retraining occurs. Each local fit uses the
current history and four single-event-toggle histories.

The loop is:

1. Replay the current history and compute its local gradients.
2. Estimate pre-encoder feature changes from adding or removing each event.
3. Rank three-event subsets by averaged squared first-order logit reconstruction error.
4. Replay the best proposal and up to seven one-event-swap alternatives; retain
   the subset with the lowest native KL.
5. Recompute around the retained history and repeat for up to four rounds.

We use Wikipedia, one native-trained TGN checkpoint and 20 consecutive
training-prefix explanation targets. All selectors receive the full native
candidate pools (8–98 events) and retain three events. AGOP receives candidate
IDs but does not use MemExplainer's attribution values.

Evaluation follows MemExplainer's selected-history replay and
**KL(original prediction || replayed prediction)**, in nats; lower is better.
Memory is rebuilt from selected events, while the original neighbor lookup
remains available. Thus, keeping three events does not restrict all information
available to the model to those three events. Selection and evaluation use the
same target's fidelity objective, rather than held-out prediction accuracy.

| Method | Mean native KL ↓ |
| --- | ---: |
| MemExplainer | 0.06479 |
| Random8, best of eight random subsets | 0.02510 |
| One-round AGOP | 0.02083 |
| Iterative AGOP with refitting | **0.00830** |
| Iterative AGOP with frozen gradients | 0.00400 |
| Random matched to selection probes | 0.01332 |
| Random matched to total replay budget | 0.00636 |

Random results estimate expected best-of-budget performance from uniform
sampled panels. The frozen control keeps the initial gradients but updates
the local mapping between event changes and replayed features.

Iterative AGOP beats MemExplainer on all 20 targets. Its mean KL improvement
is 0.05649, with a source-cluster bootstrap 95% interval of [0.01923, 0.10192].
It also improves over one-round AGOP and random8. However, frozen-gradient
iteration and total-budget-matched random achieve lower mean KL. The method
averages approximately 32 selection probes and 143 total required history
replays per target, plus gradient computation. These results do not establish
a refitting or computational-efficiency advantage.

MemExplainer is the **only external explanation method evaluated here**;
the remaining methods are controls and ablations. This is not yet a broad
SOTA comparison. Native attribution and evaluation are preserved, with
unavailable MOSEK replaced by exact enumeration of the same selection
objective. The small training-prefix sample and single checkpoint limit
generalization. Literal native evaluation checks, 160 round audits and
1,278 independent dense probe-score checks passed.

[Detailed results and audit](runs/native20_kl/REPORT.md) ·
[Protocol](PROTOCOL_KL.md) · [Run instructions](README.md)
