# D · Continuous masks, rounding and discrete repair

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | dataset | out | inside | feas | worlds | seconds |
|---|---|---|---|---|---|---|
| D_hybrid | reddit | 0.0492486 | 0.0226958 | 0.7 | 37 | 0.0620589 |
| D_hybrid | wiki | 0.020322 | 0.00832732 | 0.6 | 37 | 0.213559 |
| D_mask | reddit | 0.0596086 | 0.0981372 | 0.5 | 28 | 0.0543913 |
| D_mask | wiki | 0.0336254 | 0.0298693 | 0.6 | 28 | 0.184891 |
| gradient | reddit | 0.0450684 | 0.128571 | 0.7 | 1 | 0.0056095 |
| gradient | wiki | 0.0138265 | 0.0548719 | 0.75 | 1 | 0.0175185 |
| project_p | reddit | 0.0497187 | 0.0134551 | 0.7 | 22 | 0.0273514 |
| project_p | wiki | 0.0167914 | 0.00523557 | 0.75 | 22 | 0.0939333 |

Each step projects the continuous mask onto the capped simplex with sum k. The solver differentiates three native retained worlds, follows the worst-reference slope and projects after each step. At the end it takes exactly the top k coordinates and measures the hard mask. Three continuous steps fit the branch budget. The hybrid supplies the hard set and a magnitude incumbent to one exchange round.

| dataset | method | relaxed | rounded |
|---|---|---|---|
| reddit | D_hybrid | 0.0767663 | 0.0226958 |
| reddit | D_mask | 0.0767663 | 0.0981372 |
| wiki | D_hybrid | 0.028492 | 0.00832732 |
| wiki | D_mask | 0.028492 | 0.0298693 |

The hybrid's discrete measurement includes its later verified exchanges. Both initializers and two separate mask random seeds at k=8 are preserved. Rounding sometimes helped and sometimes hurt; weak optimization under the limited budget also matters. The experiments do not establish that all differentiable mask solvers fail. [Direct rounding by optimizer seed](tables/maskround_wiki.csv)
