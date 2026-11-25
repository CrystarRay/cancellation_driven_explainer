# Which historical features can reach a Wikipedia TGN prediction?

Backward traversal to the empty memory state found **311,446 connected event/query combinations** across ten link predictions, equivalent to **53,568,712 structurally reachable raw coordinate/query combinations** at 172 coordinates per event. The six H0 queries reproduced the original count of 184,040 exactly. Four previously unused targets contributed 127,406 more. This is the population of opportunities for influence. The functional experiment measures a subset with actual interventions. [Census by query](tables/populations.csv) · [Query registration and exclusion hashes](locks/query_census.json)

| Complete population | H0 six | Four fresh |
|---|---:|---:|
| Chronologically available event/query cells | 688,779 | 470,522 |
| Structurally connected | 184,040 | 127,406 |
| Direct raw attention only | 189 | 111 |
| Recurrent only | 183,629 | 127,079 |
| Both direct and recurrent | 222 | 216 |
| Structurally reachable raw coordinates | 31,654,880 | 21,913,832 |
| Shortest route ≥10 native updates | 175,146 | 118,668 |
| Shortest route ≥20 | 67,438 | 42,622 |
| Shortest route ≥50 | 725 | 549 |
| At least one route ≥100 | 141,944 | 96,070 |
| At least one route ≥250 | 64,429 | 44,980 |
| Connected within H0's twelve-commit range | 279 | 238 |

The fresh targets contained 29,976–36,807 connected events each. Their median connected-event age was 1.23–1.40 million seconds. A direct-only donor for q142071 was 1,653,019 seconds old. A long recurrent donor for q155254 was only 81,462 seconds old. Age and native update depth answer different questions. [Event counts and ages](tables/population_depth_coverage.csv) · [Enrolled events](tables/donors.csv)

## Depths in the complete dependency graph

| Query | Role | Events | Median shortest | 90th-percentile shortest | Deepest shortest | Longest feasible route |
|---:|---|---:|---:|---:|---:|---:|
| 135863 | Development | 26,527 | 19 | 28 | 77 | 398 |
| 139854 | Development | 26,668 | 20 | 27 | 78 | 425 |
| 143858 | Census | 29,406 | 17 | 24 | 76 | 438 |
| 147864 | Census | 30,032 | 20 | 27 | 76 | 467 |
| 151863 | Census | 35,039 | 17 | 24 | 118 | 484 |
| 155663 | Census | 36,368 | 16 | 23 | 111 | 496 |
| 142071 | Confirmation | 29,976 | 16 | 24 | 74 | 434 |
| 146466 | Confirmation | 30,050 | 18 | 26 | 80 | 439 |
| 150855 | Confirmation | 30,573 | 20 | 29 | 76 | 455 |
| 155254 | Confirmation | 36,807 | 14 | 22 | 108 | 493 |

![Complete shortest and longest route survival distributions for the original and fresh populations](figures/full_depth_tails.png)

Backward state traversal starts at the actual two-layer recent-ten native attention tree. Nonpadding recursive slots contribute one direct occurrence per event appearance. All used endpoint and neighbor memory rows contribute one path per readout occurrence. Every raw feature row on a committed last-message update reaches the updated recipient memory at depth one. Each subsequent recipient or partner memory dependence adds one. Carrying an untouched row between native batches adds zero. Within a GRU cell the previous recipient memory may enter more than one internal operation. This census counts its state-to-state edge once. Its derivatives still follow every use inside the native cell. The forward pre-commit snapshot remains common to all updates in each batch. [Backward traversal](source/census.py)

Each compressed event table stores native event and batch IDs, age, minimum and maximum path length, minimum recurrent path length, direct slot count, selected-message appearances, and exact integer endpoint/neighbor path multiplicities. A minimum recurrent depth of −1 denotes absence of a recurrent path. Numeric readers should use strings or arbitrary-precision integers for multiplicities. There is one file per query, for example [q142071](tables/events_142071.csv.gz). The joint histogram of event-level extrema preserves event weighting. A separate exact histogram counts every route by its length. In the latter, one donor can contribute a large number of routes. [Event-weighted distribution](tables/full_depth_distribution.csv.gz) · [Path-weighted distribution](tables/path_length_distribution.csv.gz)

An independent forward recurrence verified the aggregate counts. For each updated row the polynomial for new feature paths is z times (1 + recipient's old polynomial + partner's old polynomial). The coefficient of z raised to d counts paths of length d. Coefficients use exact integer arithmetic in sufficiently wide limbs. Adding all actual readout-row polynomials with their slot multiplicities and then all direct slots reproduced the total of the backward per-event counts and the maximum depth on all ten queries. This validates the structural counting convention. [Forward verification](source/path_length_histogram.py)

## Repeated occurrences and reusable work

On the four fresh queries, 79,024 event/query cells had more than one raw appearance across selected messages and attention slots. Shared parent memory states appeared 162,684 times, counting a state once per query/boundary where multiple distinct downstream uses meet. Maximum fan-out was 23. The ten queries shared between 25,614 and 35,742 event identities pairwise. The median Jaccard overlap of their sets of native (commit, recipient) memory-update ancestors was 0.864, range 0.714–0.957. This offers exact prefix reuse; it also makes query-level confidence intervals descriptive for one shared graph. [Shared-parent counts](tables/state_reuse.csv.gz) · [Cross-query overlap](tables/population_overlap.csv)

## How enrollment limits the functional results

The first two H0 confirmation queries serve as H1 development cases. Four fresh confirmation targets were chosen in chronological windows after the last development query. The deterministic rule starts with the batch nearest the center of each window, then takes its first eligible event. It excludes earlier target/event IDs, previously examined endpoint pairs, H0 target batches and already selected targets. It uses identities and timestamps only. The other four H0 queries contribute to the census alone. [Query manifest](tables/queries.csv) · [Registration algorithm](source/census.py)

For each of the six functional queries, fresh eligible donors were divided into direct, medium recurrent (minimum 2–4), long recurrent (minimum between its query-specific median and 75th percentile), and tail recurrent (minimum at or above its query-specific 90th percentile). The search covers all prior commits. Within each stratum we screened up to 64 uniformly sampled candidates, four with the fewest structural paths, and one each at the earliest and latest eligible commits. The chosen donor had the fewest distinct GRU updates lying both downstream of that donor and upstream of the query. Ties used a fixed random permutation. The measured quantity is the exact cone of possibly affected committed rows. Cone size was chosen to bound cost before observing scores, feature values or logit changes. [Donor selection and cost implementation](source/enroll.py) · [All screened donors](tables/structural_cost_screen.csv.gz) · [Locked donor manifest](locks/donors.json)

The selected fresh tail donors required 22, 24, 26 or 29 recurrent updates and touched 25–37 GRU rows. Across development and confirmation, the 419 screened tail candidates had median cone size **1,591 rows**, range 25–41,555. The 420 screened long candidates had median **10,445.5 rows**, range 14–45,393. These summaries mix the fixed random and targeted candidates. They are not population estimates. The lowest-cost donor in a depth stratum can have a different signal strength and topology than a randomly sampled donor. No feature-effect prevalence or throughput measured on the enrolled donors can be extrapolated to all 311,446 cells. The full census includes mixed routes, but the main enrollment kept recurrent-only and pure direct donors to make path types explicit. [Selected versus eligible population sizes](tables/donors.csv)

On the six functional queries the chosen long/tail pairs shared 0–22 affected GRU rows, and their unions contained 33–70 rows. The earliest registry-eligible donor was e22 at native commit zero. Depending on the fresh query, it touched **35,477–45,866 rows over 550–615 commits**. The donor with the deepest shortest route touched 465–16,241 rows on those same queries. The structural extremes are saved with their exact counts, including cases exceeding the principal replay budget. A 37-row measurement is an insufficient basis for estimating the speed of 45,866-row coalition replay. [Pairwise cone reuse](tables/paired_cone_reuse.csv) · [Extreme-donor feasibility](tables/extreme_feasibility.csv) · [Exact intervention validation](EXACT_INTERVENTION_VALIDATION.md)

## Reproduction

In the existing TemGX Python environment, run the following from a fresh sibling copy of the experiment sources with empty tables, traces, locks, and figures directories. The inherited H0/S1 query and native data utilities locate the Wikipedia event stream without loading model weights.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python source/census.py
python source/enroll.py
python source/summarize_census.py
python source/path_length_histogram.py
```

The original CPU census took 9.00 seconds across ten queries, including data setup and compressed table output. This is structural computation time. Functional evaluation costs are reported separately.
