# Historical dependency depth

H0 compares five structurally distinct donors **within each prediction query**. Every confirmed query has one direct-only donor, three recurrent-only donors at different minimum depths, and one donor with both routes. The six confirmation queries contribute 30 single-event games per checkpoint. Age, path multiplicity, recipient identity and readout branch still vary across the five cases. This design supports paired descriptions of the selected cases. It cannot establish the causal effect of increasing the depth of an otherwise identical dependency. [Locked cohort](cohort.csv) · [Full candidate inventory](tables/candidate_inventory.csv.gz)

## Native dependencies

The frozen checkpoint uses two recent-10 temporal-attention layers. Each layer retrieves actual event IDs with strictly earlier timestamps for the corresponding node and recursive query time. The graph includes a raw edge-feature occurrence for every valid attention slot and a memory occurrence for each actual node representation used at levels 0, 1 and 2. A real node appearing more than once can transmit the same historical perturbation through multiple branches. Padded slots have no path. All readouts use the materialized node memories at the query batch boundary. Events earlier in the current batch can already appear in attention while still awaiting their batch memory commit. [Checkpoint identities](CHECKPOINT_MANIFEST.json) · [Native implementation](source/native_h0.py)

Native training, validation and test replay preserves the inherited training-event omissions, split boundaries, batch size of 200, and terminal partial batches. For each participant in a committed batch, the last-message rule selects a single identity-function message. That update reads the previous recipient memory, previous partner memory, selected event's raw attributes and its time encoding. Previous recipient memory also enters the GRU hidden argument. Recipient and partner states in a commit are read from the same pre-commit snapshot. Native model weights, raw rows other than the intervention, chronology, neighbor retrieval and padding masks remain fixed in each feature game. [Native replay](source/native_h0.py) · [Independent native audit](source/independent_native.py)

Depth counts the GRU updates traversed by a raw-feature path, starting with the update into which the donor feature is first injected. A memory row carried unchanged through many event batches increases elapsed time without adding depth. Direct raw-feature slots have depth zero. Backward dynamic programming counts paths over the fixed message/attention graph. Paths are distinct at the level of committed states and readout slots. The recipient's two uses inside a single GRU cell collapse to one state dependency for counting, while differentiation includes both uses. Channels, repeated occurrences within a cell operation and attention heads are also outside the path-counting unit. There is no claim that paths counted separately have independent effects. [Graph construction](source/depth_graph.py) · [Independent path audit](audit/independent_path_counts.csv)

The roster includes each event's minimum depth, minimum recurrent depth, maximum depth, recurrent depth histogram, direct-slot count and native event-to-query age. Endpoint path counts use final readout memory **row identity**, even when an endpoint row reappears as a neighbor at an inner attention layer. Neighbor paths reach other rows. Both counts can be positive for one event. Layer and slot coordinates are available for representative and full active dependencies. [Shortest and longest witnesses](traces/path_witnesses.csv) · [Active event graphs](traces/test_active_graphs.json) · [Donor activity statistics](tables/donor_activity.csv)

## Enrollment and feasibility

Two development intervals and six later confirmation intervals were specified before attribution. Within an interval the procedure scans batches nearest its midpoint, then events in their original order. It rejects prior target IDs and target endpoint pairs, repeated selections, nonchronological candidates, and queries missing a dependency class. Within an accepted query it samples uniformly from registry-eligible donors in each class using an event- and class-specific deterministic seed. The registry contained 4,188 distinct excluded event IDs. The six confirmation queries were drawn from distinct native batches and have distinct endpoint pairs. They share portions of the same historical Wikipedia graph. [Registry and hashes](locks/cohort.json) · [Screening log](tables/query_screen.csv)

Four development query candidates and ten confirmation query candidates reached the logged completeness screen. Two development and four confirmation candidates lacked at least one required class. Across the six accepted confirmation queries, there were 688,779 chronologically preceding event/query cells and 184,040 structurally connected cells across the complete history. The bounded donor search covered 12 preceding native commits and earlier visible events in the current query batch. Of 14,262 chronological cells in that window, 279 were structurally connected and 236 were eligible after registry and chronology checks. The 183,761 connected cells outside this window were unattempted. These totals count one cell per query and event, so an event can contribute to multiple queries. All 30 selected donors admitted complete feature replay across all three seeds. Feature values, gradients, and measured effects played no role in eligibility. [History-wide census](tables/history_coverage.csv) · [Registry-eligible inventory](tables/candidate_inventory.csv.gz)

| Confirmation class | Connected within window | Eligible | Sampled | Min recurrent depth range | Max recurrent depth range | Slot/state path count range | Median elapsed seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct only | 16 | 15 | 6 | — | — | 2–4 | 24,282.5 |
| Short recurrent only | 47 | 43 | 6 | 1 | 1 | 1–4 | 16,590.5 |
| Medium recurrent only | 89 | 69 | 6 | 2–3 | 2–7 | 2–99 | 22,781 |
| Long recurrent only | 80 | 70 | 6 | 4–5 | 4–8 | 3–99 | 35,035.5 |
| Mixed | 47 | 39 | 6 | 1–3 | 1–9 | 6–352 | 40,466.5 |

Short, medium and long categories use minimum recurrent depth of one, two or three, and four or more respectively. The overall minimum of every mixed case is zero. The two development queries had 51,659 connected event/query cells across their complete histories, 107 connected cells within the bound, 93 registry-eligible cells, and ten enrolled donors. The bound limits which donor can be selected. For a selected donor the entire intervening computation to the query is represented, with earlier unaffected history supplied by exact native state. [Development and confirmation counts](tables/history_coverage.csv)

For example, the raw features of event 133957 reached query 135863 through committed updates on node 8268 at native batches 516, 517 and 518. Its state entered the message to node 69 in batch 521. The next relevant commit on node 69 was batch 525. The query read node 69 at level zero of the recursive embedding in slot 7. This five-update path ends in a retrieved neighbor memory, illustrating why differentiating only the final two endpoint memories can miss historical feature dependence. [Event/path witnesses](traces/path_witnesses.csv)

## Conditional forward evaluation

Each seed and split receives a fresh own-weight replay from empty memory. Immutable records hold the complete original native context for every selected donor. The batched oracle recomputes each affected state and every affected attention branch. Untouched branches reuse their original values exactly. Shared features route back to one leaf per historical event and coordinate. The six-query confirmation cache needed one replay per seed, measured at 2.28–2.62 seconds for the native replay component. Capture time, data/model setup, hashes and maximum resident size are recorded separately by seed. [Seed 11](contexts/seed11/test_cost.json) · [Seed 29](contexts/seed29/test_cost.json) · [Seed 47](contexts/seed47/test_cost.json)

## State-level linearity control

We tested whether finite historical feature replacement moves downstream GRU states away from their observed-point tangent. For every held-out donor and checkpoint we tested its entire row, plus three singleton coordinates chosen at the 25th, 50th and 75th percentiles of nonzero absolute reference distance. At every affected GRU state we compared the native finite change with a JVP at the observed raw row. We combined squared vector norms across affected state records **within each probe** before taking ratios. Direct-only cases have no affected GRU state. The maximum absolute state-tangent error against centered finite differences was 2.19 × 10⁻⁸. [Probe implementation](source/state_tangent.py) · [Per-probe results](tables/state_tangent_per_probe.csv)

At the full reference dose, the median relative state error was 0.863% over 216 singleton probes and 30.32% over 72 whole-row probes. For singleton interventions it was 0.863%, 0.882%, 0.854% and 0.864% in the short, medium, long and mixed classes, respectively. At 1% dose, median residuals relative to the scaled tangent norm were 0.0086% for singletons and 0.334% for full rows. Each full dose ratio uses the measured finite state displacement as denominator. These descriptive probe counts include repeated seeds and graph identities. Whole-row replacement reveals substantial recurrent curvature in some queries, while the three reference-distance-quantile singleton samples provide little evidence of increasing relative state linearization error with path depth. This diagnostic concerns internal state space. Downstream logit sensitivity can amplify or suppress the same residual. [Summary](tables/state_tangent_summary.csv) · [Summary code](source/summarize_state_tangent.py)

From an isolated copy of the output tree with the inherited data and frozen checkpoints available, run the following commands from this directory. Set OpenBLAS, MKL and OpenMP to one thread. The native cache and subsequent diagnostics use the PyTorch environment used by R0/FEX3.

```bash
python source/depth_graph.py
python source/structure_audit.py
python source/path_examples.py
for seed in 11 29 47; do
    python source/native_h0.py cache "$seed" dev
    python source/native_h0.py cache "$seed" test
    python source/state_tangent.py "$seed" test
done
python source/summarize_state_tangent.py
```
