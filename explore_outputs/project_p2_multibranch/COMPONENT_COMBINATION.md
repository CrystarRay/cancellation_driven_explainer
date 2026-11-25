# G2 · Controlled component addition

Out and inside are unseen mean and common-panel worst absolute retained-logit errors. Feas is the proportion meeting the minimum predicted-class suppression floor. Worlds count selection only.

| method | dataset | out | inside | feas | worlds | maxworlds | seconds |
|---|---|---|---|---|---|---|---|
| plus_both | reddit | 0.0499184 | 0.0172212 | 0.583333 | 26 | 28 | 0.0364578 |
| plus_both | wiki | 0.0259563 | 0.280601 | 0.5 | 23.75 | 28 | 0.112479 |
| plus_refresh | reddit | 0.0497136 | 0.0171439 | 0.583333 | 26.75 | 28 | 0.0373995 |
| plus_refresh | wiki | 0.0259343 | 0.280621 | 0.5 | 26 | 28 | 0.116908 |
| plus_stop | reddit | 0.0497289 | 0.0200165 | 0.583333 | 22 | 22 | 0.0263582 |
| plus_stop | wiki | 0.0275798 | 0.281218 | 0.5 | 21 | 22 | 0.0833495 |
| project_p | reddit | 0.0513962 | 0.0179698 | 0.666667 | 22 | 22 | 0.0255954 |
| project_p | wiki | 0.025279 | 0.2804 | 0.583333 | 22 | 22 | 0.0826857 |
| refresh_alone | reddit | 0.052147 | 0.0175211 | 0.666667 | 27 | 28 | 0.0401481 |
| refresh_alone | wiki | 0.0254759 | 0.282516 | 0.583333 | 26 | 28 | 0.117133 |
| starting | reddit | 0.0497289 | 0.0200165 | 0.583333 | 22 | 22 | 0.0267616 |
| starting | wiki | 0.0275655 | 0.281211 | 0.5 | 22 | 22 | 0.0834968 |
| stop_alone | reddit | 0.0513962 | 0.0179698 | 0.666667 | 22 | 22 | 0.0263145 |
| stop_alone | wiki | 0.0252834 | 0.280415 | 0.583333 | 20.5 | 22 | 0.0811162 |

The registered order added stopping first, then tested conditional refresh. Stopping saved measured worlds within the quality tolerances. Adding refresh to that candidate passed the joint development rule for a relative unseen gain. The table includes the starting method, each component alone on the baseline, either addition to the winner, and their combination. Six targets across two datasets are enough for this bounded selection decision but weak evidence of a general component interaction. The full candidate was average-panel measured exchange with stopping and conditional refresh.
