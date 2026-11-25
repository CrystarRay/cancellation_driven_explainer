# ReLoSwap

ReLoSwap (Reference-Local Swap Search) is the presentation name for the frozen selector released as P6. The public Python class retains its experimental identifier, `TemporalFeatureExplainerP6`.

- [Selection and native proposal acceptance](source/search6.py)
- [Signed subset initialization](../sota_feature_explainer_research/source/selection_p.py)
- [Public Python API](source/api6.py) and [registered-query CLI](source/explainer6.py)
- [Frozen settings and source digests](locks/freeze.json)
- [Algorithm and model-call accounting](ALGORITHM.md)
- [Verified Reddit example, query 583726](examples/reddit_gain.json)
- [Cross-model experimental figures](../../research_figures/p6_experiments/FIGURE_INDEX.md)

## Native execution

The archived public adapter supports Wikipedia TGN and Reddit TGAT. Running it requires the qualified research environment with native models, original event features, historical replay assets, third-party model code and the prior-stage files identified in the [reproduction guide](REPRODUCE.md). This source release includes the frozen implementation, fitting and query manifests, checkpoint identities and example outputs. A source checkout alone is insufficient for live inference.

In that environment, run the following from this directory to explain the example query. The CLI writes to a new output path.

```sh
./run.sh source/explainer6.py reddit 583726 --seed 0 -k 8 -d 1152 --out /tmp/reloswap_583726.json
```
