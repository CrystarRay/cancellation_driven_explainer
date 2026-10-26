# CancellationExplainer: a standalone cancellation-driven explainer for temporal GNNs

`CancellationExplainer` explains a link prediction of a pretrained TGAT or TGN model. It returns either:
- a **counterfactual**: a small set of past events whose deletion flips or lowers the prediction; or
- a **factual explanation**: a small set of events that, kept alone, reproduce the prediction.

It works under a hard budget of full model forwards.

## How it works
- **Scorer: signed per-route packets** (`bench/packets.py`).
  - Each event's effect is decomposed into per-context, per-head attention-output deltas of the explained model.
  - Interactions within a context come from first- and second-order terms.
  - Two refinements are included: a TGN complement expansion, and a TGAT Möbius completion.
  - The packets predict the model's output for *any* candidate subset without running the model. They show where
    events cancel or reinforce each other along different routes.
  - An online ridge correction, fitted on the native forwards spent so far, corrects the surrogate during the search.
- **Search (our own design), in phases:**
  - **A:** a packet-scored beam pool built from single additions and synergy/group blocks.
  - **B:** scorer-pruned native greedy.
  - **E:** a packet-screened cross-entropy search over event subsets. The draws are Gumbel-top-k, initialised from a
    packet Banzhaf value and a cancellation index, and updated from the native elites in Jaccard-diverse batches.
  - **C:** local search with add, remove, swap and synergy-block moves, plus at-cap block-swaps and 2-step ejections.
  - Each native forward goes to the set the packet scorer ranks best among those not yet evaluated.
- **Generic rules:** hop-canonical sets (a 2-hop event is an exact no-op while none of its 1-hop connectors is present)
  and the empty factual candidate.

The method uses no component of QIEA-TGX / QIEA-TGX+ or of any other explainer (see
`benchmark/INDEPENDENCE_VERIFIER_BRIEF.md`).

## Dependencies
- `numpy`, `torch`;
- `bench/packets.py` (the scorer);
- `bench/common.py` (neutral helpers: native evaluator, hop structure, canon).

`packets.py` needs the explained model object: a TGAT `TGAN` or a TGN with `embedding_module`, with frozen memory and
dropout off.

## Using it on a TGAT / TGN model without the benchmark

```python
from bench.standalone import CancellationExplainer

# model: a loaded TGAT/TGN torch module in eval mode
# case: {"candidates": [event ids of Ec], "hops": [[one_hop_event, two_hop_event, ...], ...],
#        "target": (u, v, t, event_index), "floor_caps": {"0.2": cap}, "case_id": "..."}
explainer = CancellationExplainer(model, backbone="tgn", kind="cf_existed", phi=0.2,
                                  phases="EC", canon=1, fast_tgn=1, tgn_pairs=1, tgn_bidir=2, mobius=1, c_capswap=1)

def forward(kept_event_ids):
    """The model's logit for the target link when only kept_event_ids (a subset of Ec) are present."""
    return float(model.get_prob(u, v, t, edge_idx_preserve_list=kept_event_ids, logit=True))

record = explainer.explain(case, forward)
record["explanation"]          # deleted events (counterfactual) or kept events (factual)
record["full_forward_calls"]   # <= budget (default 500), including f(Gc)
```

Explanation types (`kind`): `cf_existed`, `cf_nonexisted`, `fac_existed`, `fac_nonexisted`.

Factual types additionally use `bidir=1, density_feats=1, allow_empty=1`. Defaults are in `explainer.py` (`DEFAULTS`).

Inside the benchmark, `bench/standalone_adapter.py` loads the model through the shared host and supplies `forward`.
Select it in a node with `method: standalone`.
