# Backward elimination on four separate links per dataset

We tested fewer rounds, fewer probes, two native reference rows, a simpler start, removal of the measured intercept, and removal of the all-replaced target evaluation. The table gives one-sided 95% upper paired deterioration, with all four budgets clustered by target link. Acceptance required panel ≤0.001, unseen ≤0.002 and no increase in worlds or backwards on either dataset.

| removal | accepted | wiki_panel_upper | wiki_unseen_upper | reddit_panel_upper | reddit_unseen_upper |
| --- | --- | --- | --- | --- | --- |
| shorter | False | 0.000976955 | -2.30294e-05 | 0.00943993 | 0.0098121 |
| one_probe | False | 0.00010039 | 0.00235755 | 0.000494018 | 0.00222787 |
| two_refs | False | 0.00173643 | 0.00145733 | 0.0469824 | 0.00375291 |
| simple_start | False | 6.08042e-05 | 0.00440778 | 0.0025066 | 0.0168407 |
| no_anchor | False | 0.000637497 | 0.00366361 | 0.00842266 | 0.00403668 |
| no_empty_replay | True | 0 | 0 | 0 | 0 |

| dataset | method | panel | unseen | suppression | worlds | backwards | warm_s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 0.0176357 | 0.0607452 | -0.000478561 | 26.3125 | 2.6875 | 0.0535419 |
| reddit | P3 | 0.0647551 | 0.0828991 | 0.0470033 | 40 | 1 | 0.0581781 |
| reddit | full | 0.0189566 | 0.0530955 | -0.0111534 | 21.8125 | 1 | 0.041447 |
| reddit | no_anchor | 0.025013 | 0.0554737 | -0.0103524 | 21.8125 | 1 | 0.0425194 |
| reddit | no_empty_replay | 0.0189566 | 0.0530955 | -0.0111534 | 18.8125 | 1 | 0.0386683 |
| reddit | one_probe | 0.0192156 | 0.0550658 | -0.00890695 | 13 | 1 | 0.0349667 |
| reddit | shorter | 0.0260083 | 0.0598896 | -0.0126693 | 15.8125 | 1 | 0.034493 |
| reddit | simple_start | 0.0175188 | 0.0619411 | -0.00290665 | 22 | 1 | 0.0414387 |
| reddit | two_refs | 0.0445752 | 0.0520487 | 0.00230997 | 14.875 | 1 | 0.0368604 |
| wiki | P2 | 0.00153848 | 0.0159964 | -0.014347 | 22.9375 | 2.4375 | 0.208282 |
| wiki | P3 | 0.0186684 | 0.0279226 | 0.00322298 | 40 | 1 | 0.23593 |
| wiki | full | 0.00221888 | 0.015153 | -0.0132013 | 22 | 1 | 0.178257 |
| wiki | no_anchor | 0.00190898 | 0.015975 | -0.0135157 | 22 | 1 | 0.170312 |
| wiki | no_empty_replay | 0.00221888 | 0.015153 | -0.0132013 | 19 | 1 | 0.155661 |
| wiki | one_probe | 0.00227065 | 0.0163097 | -0.0130561 | 13 | 1 | 0.147893 |
| wiki | shorter | 0.00275397 | 0.0139421 | -0.012855 | 16 | 1 | 0.157058 |
| wiki | simple_start | 0.00148527 | 0.0166038 | -0.014266 | 22 | 1 | 0.170532 |
| wiki | two_refs | 0.00332612 | 0.0149611 | -0.0118836 | 15 | 1 | 0.164686 |

Only the three all-replaced native worlds were dispensable. Neither starting set uses this target in the retained policy, and native measurements anchor subsequent proposals. Thus the masks from full and pruned policies coincide. Each fresh primary confirmation case saved three selection worlds. Compute savings are smaller once the 22 separate verification worlds are counted.

A post-freeze release audit reapplied the five other deletions to the reduced policy on the original pruning links. All five again failed at least one registered test. This audit supplied no input to model selection or the independent run. [Reduced-policy deletion results](tables/prune_recheck.csv)

[figures/15_pruning.png](figures/15_pruning.png)
