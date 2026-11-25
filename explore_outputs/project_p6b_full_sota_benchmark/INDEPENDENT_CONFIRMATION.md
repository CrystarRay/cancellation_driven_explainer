# Separate prospective link check

The 512-setting principal study completes baselines retrospectively on known P6 confirmation links. A separate prospective check enrolled four additional links per dataset, one per chronological window, with prior target pairs excluded. It holds out donor values, uses d=1,152, all four feature budgets, one seed per dataset and independent native verification. Each dataset therefore contributes four link clusters to these measurements. These observations were excluded from retrospective intervals.

| dataset | method | links | settings | panel | unseen | suppression | worlds | back |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reddit | P2 | 4 | 16 | 0.27579 | 0.83827 | 0.2984 | 25 | 2 |
| reddit | P6 | 4 | 16 | 0.21187 | 0.79632 | 0.28247 | 18 | 1 |
| reddit | author8 | 4 | 16 | 0.64604 | 0.87693 | -0.064802 | 17957 | 0 |
| reddit | ig | 4 | 16 | 0.63666 | 0.89434 | -0.00067697 | 16 | 4 |
| reddit | ordinary | 4 | 16 | 0.32514 | 0.85065 | 0.26391 | 19 | 1 |
| reddit | wrap_author8 | 4 | 16 | 0.31116 | 0.84235 | 0.31232 | 17979 | 1 |
| reddit | wrap_ig | 4 | 16 | 0.28777 | 0.83203 | 0.32072 | 38 | 5 |
| wiki | P2 | 4 | 16 | 0.074112 | 0.3938 | 0.10396 | 23.312 | 1.4375 |
| wiki | P6 | 4 | 16 | 0.061485 | 0.37096 | 0.098787 | 18 | 1 |
| wiki | author8 | 4 | 16 | 0.1779 | 0.33953 | 0.022218 | 17953 | 0 |
| wiki | ig | 4 | 16 | 0.17257 | 0.33251 | 0.034059 | 16 | 4 |
| wiki | ordinary | 4 | 16 | 0.078074 | 0.38801 | 0.096821 | 19 | 1 |
| wiki | wrap_author8 | 4 | 16 | 0.079692 | 0.3976 | 0.10098 | 17975 | 1 |
| wiki | wrap_ig | 4 | 16 | 0.076115 | 0.39587 | 0.10218 | 38 | 5 |

[Paired linkwise prospective differences](tables/prospective_paired.csv) · [Prospective IDs](locks/fresh.json) · [New donor references](locks/fresh_refs.json) · [Prospective native outputs](runs/fresh)
