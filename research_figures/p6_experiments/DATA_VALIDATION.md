# Evidence and validation

ReLoSwap is the display name of the frozen method stored as `P6`. The stored identifiers in the source tables are preserved for joins and reproducibility. All plots use previously recorded measurements.

## Native outputs and cohort separation

- The principal source is `explore_outputs/final_cross_model_historical_feature_explainer/`. The extraction script read 53,432 result rows in `tables/measurements.csv` and 2,924 per-context `runs/*/*/native.npz` archives. For each result it indexed the verified retained logits, subtracted the factual logit and recomputed the mean absolute discrepancy over the original three panel references and eight withheld references separately. Maximum discrepancy from the ledger was 1.34e−15 logits or less. The script checked candidate-address uniqueness and uniqueness of each method, dataset, model, seed, link, width and budget combination.
- The fresh raw-feature study used 24 target links per dataset. Repeated budgets, references and Wikipedia TGN seeds are grouped within link. Full-coverage means weight links equally within each setting. UCI uses past-derived input-channel interventions and appears separately in Figures 6 and 8.
- The ablation source is `explore_outputs/project_p6_retained_state_search/tables/prune.csv` and the corresponding 16 native archives. All 224 rows passed the same keep-logit checks within 2.23e−16. This original pruning cohort has four links per dataset, widths 576 and 1,152, budgets 8 and 32, and seeds 11 (Wikipedia TGN) and 0 (Reddit TGAT). The six executed ablations are shown. The archive contains no isolated removal of multi-reference balancing with gradient origin, initializer and all other choices fixed. The one-reference-gradient and magnitude-initializer ablations each change the policy setting named in the figure.
- The earlier retrospective P6-B `tables/settings.csv` contains 512 main P6 results on 16 links per dataset. Their means are 0.02694005 (Wikipedia TGN) and 0.26152322 (Reddit TGAT). Those widths, queries and historical estimates are recorded separately in `data/historical_p6b.csv`; the four-setting figures use the later cross-model study.
- `data/audit.json` records native-archive counts, numerical discrepancies and SHA-256 hashes of the source ledgers. The exact plotting inputs are included.

## Independent checks on the four reported values

| Setting | ReLoSwap | Gradient + Search | Relative error reduction |
|---|---:|---:|---:|
| Wikipedia TGN | 0.02665727 | 0.03006518 | 11.3% |
| Wikipedia TGAT | 0.07171668 | 0.09075937 | 21.0% |
| Reddit TGN | 0.04137483 | 0.04548982 | 9.0% |
| Reddit TGAT | 0.28537232 | 0.35754009 | 20.2% |

Relative reduction uses Gradient + Search error as the denominator. Both saved paired intervals support the direction in each row for in-panel retention. The four withheld-reference comparisons with this comparator are inconclusive under the same rule.

## Runtime, uncertainty and incomplete coverage

- Figure 3 uses `tables/clocks/*.json` and the archived timing definition in `source/clocks_baselines.py`. The measured elapsed process time includes imports, model setup, preparation and all four requests through verification, divided by four. Each accuracy coordinate is the mean of those same four requests. The raw-feature clocks use the first four links, one seed, d=72 and k=4. They do not establish the runtime ordering at larger widths, and concurrent host load can affect close timings. Each setting's frontier minimizes both elapsed seconds and error over all 16 methods in that panel. Lines connect observed frontier points for readability.
- The Figure 7 point estimates and both 95% intervals were reproduced from matched native records for all 16 displayed comparisons. The pairs match dataset, architecture, query, seed, width and feature budget. Mean within each link precedes resampling. The registered percentile bootstrap uses 12,000 draws, NumPy seed 684; the block sensitivity resamples six means from consecutive groups of four windows. Absolute agreement with the stored endpoints was within 1e−12. These intervals are pointwise.
- The heatmap follows `tables/paired.csv` and `tables/coverage.csv`. A supported classification requires at least 12 links and both intervals to exclude zero in the same direction. Descriptive small-cohort estimates are displayed as inconclusive. Not comparable identifies the UCI-specific extension on raw-feature datasets. Not completed identifies zero completed masks. Partial coverage, including a subset of budgets or widths on otherwise complete links, has an asterisk.
- Figure 1 uses the full-coverage adapted Owen runs. Cap-limited Owen and greedy tiers appear in the status matrix. High-cap raw forward greedy completed two links per setting across all widths and budgets; Figure 1 matches ReLoSwap to the same query, seed, width and budget. The lower-cap raw backward-greedy run produced no eligible masks. A separately clocked small-game backward-greedy run appears in Figure 3.

## Uncertainty bands on the presentation curves

Figures 2 and 5 and their single-panel exports use pointwise 95% percentile bootstrap intervals. At each observed budget or width, the calculation first averages all repeated seeds and the other experimental dimension within each target link. It then resamples the 24 links with replacement 12,000 times (seed 684). The 128 plotted means were checked against the validated budget and width tables. Lines start at the smallest measured value (k=4 or d=72). The bands describe variation in the method mean across links; Figure 7 supplies the paired and chronological-block analyses for differences between methods.
