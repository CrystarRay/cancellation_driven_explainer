# Signed predicted-class suppression

| dataset | method | suppression | minsup | absolute | signed_logit | feasible |
|---|---|---|---|---|---|---|
| reddit | ablation | 0.0135536 | -0.0573564 | 0.106955 | 0.0026526 | 0.642857 |
| wiki | ablation | 0.0152568 | -0.034723 | 0.0612609 | 0.0121643 | 0.611111 |
| reddit | final | 0.0208974 | -0.0557873 | 0.105604 | 0.0153506 | 0.553571 |
| wiki | final | 0.0142447 | -0.0447054 | 0.0674919 | 0.0141615 | 0.564815 |
| reddit | gradient | 0.00871746 | -0.0616114 | 0.105859 | -0.00302317 | 0.642857 |
| wiki | gradient | 0.0151856 | -0.0342659 | 0.0613398 | 0.0110002 | 0.615741 |
| reddit | ig | 0.0124468 | -0.0565478 | 0.104547 | 0.00197739 | 0.678571 |
| wiki | ig | 0.0161899 | -0.0336097 | 0.0612423 | 0.0126425 | 0.615741 |
| reddit | owen | 0.00991082 | -0.0588442 | 0.102847 | -0.000196548 | 0.642857 |
| wiki | owen | 0.0154524 | -0.034193 | 0.0609833 | 0.0122584 | 0.606481 |
| reddit | project_p | 0.0258039 | -0.0536352 | 0.108924 | 0.021249 | 0.553571 |
| wiki | project_p | 0.0142382 | -0.0442683 | 0.0677336 | 0.0143225 | 0.560185 |
| reddit | refresh | 0.0206326 | -0.0553888 | 0.104213 | 0.0164008 | 0.553571 |
| wiki | refresh | 0.014401 | -0.0438431 | 0.0673292 | 0.0143428 | 0.569444 |
| reddit | s4 | -0.0470299 | -0.114332 | 0.209819 | -0.0400982 | 0.446429 |
| wiki | s4 | 0.016136 | -0.0291557 | 0.0833586 | 0.0097226 | 0.597222 |

Mean signed class suppression, minimum signed class suppression, and mean absolute removal measure different things. Mean suppression was positive for P2 on both graphs, while minimum suppression averaged negative. Factual class sign is applied independently to each target. A floor can be negative; satisfying it allows a limited increase in the predicted-class logit. Both methods met the registered floors only about half the time on confirmation. Direct constrained search in Branch A improved the fraction of qualifying cases at a cost in retention. The callable explicitly reports the floor and whether it was met.
