# Efficient Historical Feature Explanation for Temporal Graph Neural Networks via Reference-Local Search

**P6 finds small sets of original historical features that preserve the model's link score well on the three references used for selection.** The frozen method achieved lower mean in-panel error than the registered feature-Owen-plus-search comparator on both predictors, using 18 selection worlds and one backward call over three reference histories.

| Retrospective paired benchmark | Wikipedia TGN | Reddit TGAT |
|---|---:|---:|
| P6 mean in-panel error | 0.02694 | 0.26152 |
| Adapted author feature Owen + common search | 0.03015 | 0.35954 |
| P6 minus comparator, adjusted 97.5% interval | −0.00321 [−0.00502, −0.00173] | −0.09802 [−0.16235, −0.05431] |
| Links favoring P6 on panel error | 16 of 16 | 15 of 16 |
| P6 / comparator standalone seconds | 8.87 / 523.68 | 2.39 / 127.27 |

The benchmark used identical pools of 576 or 1,152 raw event-feature coordinates and kept 4, 8, 16 or 32. The 512 settings represent 32 links. Uncertainty accounts for repeated settings within each link. Standalone time charges preparation, attribution, search and independent verification. The Owen comparison uses the pinned author solver with eight outer samples and an inner sample cap of 192 in a fixed-time, fixed-topology game.

**The choice changes with the objective.** Native forward greedy achieved lower Reddit panel error (0.22071), at an average of 19,673 selection worlds. On eight withheld Reddit donors, P2 achieved 0.61054 error and P6 achieved 0.65054. P6 also produced less signed Reddit suppression than Owen plus search. The class-project contribution is an efficient, auditable sparse-selection method with a measured domain of usefulness.

## Presentation and evidence

- [Seven-page paper plus references and appendix](report/report.pdf) · [LaTeX source](report/main.tex) · [Bibliography](report/references.bib)
- [15-slide presentation](slides/presentation.pdf) · [Editable source](slides/presentation.tex) · [Speaker script](slides/speaker_script.md)
- [Real eight-feature explanation with native logits](reproducibility/examples/complete_native_explanation.json) · [Withheld-donor failure example](reproducibility/examples/transfer_failure_reddit.json)
- [Main results and resource counts](tables/retrospective.csv) · [Paired intervals](tables/paired_checks.csv) · [Prospective results](tables/prospective.csv) · [Pruning results](tables/pruning.csv)
- [Reproduction instructions](reproducibility/README.md) · [Frozen policy](reproducibility/manifests/p6/final.json) · [Evidence archive](reproducibility/evidence.tar.gz) · [Final audit](FINAL_AUDIT.md)
