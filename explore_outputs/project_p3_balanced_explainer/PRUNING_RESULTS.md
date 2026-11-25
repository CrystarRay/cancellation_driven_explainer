# Final pruning decisions

Zero of five removals passed on both datasets. One fewer round saved 12 worlds per call but cost 12.5 percentage points of floor attainment on Reddit. One probe per stage saved 18 worlds but raised Reddit unseen error by 0.00371. The independently rerun full and released procedures returned identical masks and logical costs. Timing differences are run-to-run variation.

| operation | dataset | panel | unseen | floor | worlds | removed |
|---|---|---|---|---|---|---|
| one_round | reddit | -0.0014266 | 0.0023247 | -0.125 | -12 | False |
| one_round | wiki | 0.00031295 | 2.5501e-05 | 0 | -12 | False |
| one_probe | reddit | -0.0004898 | 0.0037128 | 0 | -18 | False |
| one_probe | wiki | -0.00037703 | 0.0016016 | 0 | -18 | False |
| smaller_panel | reddit | 0.0096972 | -0.004885 | -0.125 | -13 | False |
| smaller_panel | wiki | 0.0013152 | -0.0049783 | 0 | -13 | False |
| no_feedback | reddit | -0.00058604 | 0.0016942 | -0.125 | 0 | False |
| no_feedback | wiki | 0.0015447 | 0.00010905 | 0 | 0 | False |
| no_constraint | reddit | -0.013495 | -0.0076668 | -0.125 | 0 | False |
| no_constraint | wiki | -0.010014 | 0.0043616 | 0 | 0 | False |

Differences above are simplified minus full. [Absolute measurements](tables/prune_all.csv) · [Per-probe trajectories](tables/probes.csv)

[Proposal-family evaluation counts, incumbent improvements and unique winners](tables/proposal_pruning.csv). Each evaluated proposal cost six worlds. All single swaps were forecast on CPU before selective replay.
