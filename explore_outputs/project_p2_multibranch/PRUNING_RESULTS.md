# G3 · Backward elimination

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | dataset | out | inside | feas | worlds | maxworlds | seconds |
|---|---|---|---|---|---|---|---|
| common_worst | reddit | 0.0915645 | 0.0257769 | 0.625 | 26.6875 | 28 | 0.0353224 |
| common_worst | wiki | 0.0732273 | 0.00802432 | 0.75 | 23.875 | 28 | 0.153944 |
| full | reddit | 0.0912589 | 0.0328204 | 0.6875 | 26.875 | 28 | 0.0361163 |
| full | wiki | 0.0715744 | 0.00910446 | 0.75 | 24.4375 | 28 | 0.174959 |
| initial_only | reddit | 0.0926278 | 0.0731565 | 0.6875 | 10 | 10 | 0.0186446 |
| initial_only | wiki | 0.0714396 | 0.0116235 | 0.75 | 10 | 10 | 0.061223 |
| no_alternate | reddit | 0.100207 | 0.0331994 | 0.75 | 26.5 | 28 | 0.0356703 |
| no_alternate | wiki | 0.0737846 | 0.0110206 | 0.75 | 23.5 | 28 | 0.141584 |
| no_feedback | reddit | 0.0903101 | 0.0601202 | 0.6875 | 27.25 | 28 | 0.0362144 |
| no_feedback | wiki | 0.0707319 | 0.0104723 | 0.75 | 25 | 28 | 0.172244 |
| no_refresh | reddit | 0.0865332 | 0.0388091 | 0.6875 | 21.625 | 22 | 0.0238161 |
| no_refresh | wiki | 0.0716972 | 0.00918032 | 0.75 | 20.125 | 22 | 0.105684 |
| no_stop | reddit | 0.0911916 | 0.032745 | 0.6875 | 27.4375 | 28 | 0.036085 |
| no_stop | wiki | 0.0719767 | 0.0090404 | 0.75 | 27.25 | 28 | 0.168593 |
| one_no_feedback | reddit | 0.0921303 | 0.0622726 | 0.6875 | 18.625 | 19 | 0.0330229 |
| one_no_feedback | wiki | 0.0707865 | 0.0105882 | 0.75 | 17.5 | 19 | 0.107979 |
| one_round | reddit | 0.0926729 | 0.0379112 | 0.75 | 18.625 | 19 | 0.0333106 |
| one_round | wiki | 0.0716106 | 0.00933114 | 0.75 | 17.5 | 19 | 0.108064 |
| one_simple | reddit | 0.104093 | 0.0539158 | 0.75 | 18.8125 | 19 | 0.0341682 |
| one_simple | wiki | 0.0728246 | 0.0131253 | 0.75 | 16.9375 | 19 | 0.101504 |
| panel_five | reddit | 0.087619 | 0.0330568 | 0.6875 | 44.75 | 46 | 0.0683042 |
| panel_five | wiki | 0.0720864 | 0.0123816 | 0.75 | 42.25 | 46 | 0.243622 |
| panel_one | reddit | 0.0832097 | 0.151104 | 0.5625 | 6.5 | 10 | 0.0177779 |
| panel_one | wiki | 0.0740667 | 0.0201032 | 0.75 | 7.25 | 10 | 0.0821115 |
| project_p | reddit | 0.0867629 | 0.0314341 | 0.6875 | 22 | 22 | 0.0311382 |
| project_p | wiki | 0.0704215 | 0.0063326 | 0.75 | 22 | 22 | 0.108956 |
| three_round | reddit | 0.0933305 | 0.0317771 | 0.6875 | 35.125 | 37 | 0.0637982 |
| three_round | wiki | 0.0715744 | 0.00910446 | 0.75 | 29.6875 | 37 | 0.184136 |
| two_round | reddit | 0.0912589 | 0.0328204 | 0.6875 | 26.875 | 28 | 0.0361163 |
| two_round | wiki | 0.0715744 | 0.00910446 | 0.75 | 24.4375 | 28 | 0.174959 |
| use_stop | reddit | 0.0912589 | 0.0328204 | 0.6875 | 26.875 | 28 | 0.0361163 |
| use_stop | wiki | 0.0715744 | 0.00910446 | 0.75 | 24.4375 | 28 | 0.174959 |

Removal order and acceptance decisions:

| component | before | trial | accepted |
|---|---|---|---|
| remove gradient refresh | full | no_refresh | False |
| use only the fitting mean | full | panel_one | False |
| remove final search round | full | one_round | False |
| remove residual correction | full | no_feedback | False |
| replace signed descent by greedy initialization | full | no_alternate | False |
| remove conditional stopping | full | no_stop | False |

Every tested removal failed a quality, floor or cost condition. For example removing refresh raised Reddit worst-panel error from 0.0328 to 0.0388. Removing stopping increased measured worlds. Replacing the signed-descent initialization or eliminating feedback also failed. Therefore post-combination pruning saved **zero native worlds and zero algorithm components**; the full and frozen choices have identical masks, fidelity, memory use and time. Earlier tournament elimination excluded mask gradients, double swaps, adaptive donor banks and explicit removal probes. Their exclusion should not be counted again as a pruning saving. Identical configuration aliases shared computations and native verification deduplicated identical sets.

| dataset | stage | kind | evaluated | became_incumbent | final_unique_mask |
|---|---|---|---|---|---|
| reddit | 0 | initializer | 16 | 10 | 0 |
| reddit | 0 | magnitude | 16 | 16 | 0 |
| reddit | 1 | alternative | 16 | 6 | 3 |
| reddit | 1 | preferred | 16 | 15 | 5 |
| reddit | 2 | alternative | 15 | 2 | 2 |
| reddit | 2 | preferred | 15 | 6 | 6 |
| wiki | 0 | initializer | 16 | 5 | 0 |
| wiki | 0 | magnitude | 16 | 16 | 2 |
| wiki | 1 | alternative | 14 | 0 | 0 |
| wiki | 1 | preferred | 14 | 14 | 10 |
| wiki | 2 | alternative | 13 | 0 | 0 |
| wiki | 2 | preferred | 13 | 4 | 4 |

Within each solver run proposals are unique. The final-mask column records which probe supplied the final incumbent; uniqueness among probes does not quantify a counterfactual benefit if that proposal family were removed. The no-alternate, one-round, no-feedback and one-reference re-evaluations address the latter question.
