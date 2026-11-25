# What a historical feature explanation identifies

Each coordinate has an address `(historical event ID, zero-based raw column)`. The stored Wikipedia edge table contains 157,474 observed edit rows plus padding ID 0. Each observed row has 172 float64 input coordinates. Earlier FEX1 checks found unit population standard deviation for 170 columns, mean within 5.2e−13 of zero, and two constant-zero columns (4 and 90). We reuse this supplied scaling. The feature family derives from edit-text Linguistic Inquiry and Word Count features. The available data do not provide a verified coordinate-to-category dictionary. An intervention edits the vector the model consumes. An equivalent edit to the underlying text would need separate validation. [Feature audit and data source](../historical_feature_explainer_fex1/RAW_FEATURE_AUDIT.md)

## From a prediction to a coordinate address

The structurally chosen query is a positive target link in the current native 200-event batch. Its prediction uses memory committed through the preceding batch. Within this query batch the strict historical neighbor finder can already see events preceding the query timestamp. For Level 1 the explainer varies the previous native batch's last event for the target's source. For Level 2 it also varies that batch's last event for the target's destination. The events have distinct IDs. Their flattened ordering is source-recipient event first, destination-recipient event second. Level 2 flat index 173 therefore denotes column 1 of the second event. The words “source” and “destination” here identify the donor selection rule. Either donor can influence several downstream computations.

Each selected event's observed value shares a single differentiable input across its uses. In the preceding batch it supplies the edge block of every last-selected recipient message using that event. The 688-dimensional message consists of the recipient and partner pre-batch memories, the 172 edge features and time encoding. A GRU update for any touched row depends on the pre-batch snapshot of both endpoints. Holding all other selected messages fixed is exact here because all simultaneous native updates consume that same pre-batch snapshot. A previous event can be overwritten as the nonqueried recipient's last message in this group. We explicitly test the original last-message branch for each endpoint.

The modified post-batch rows enter every occurrence of those nodes in the query's original two-layer, two-head recent-ten temporal readout. The original feature row also enters every direct or recursively retrieved historical attention slot with that event ID. When both events share a tree branch their contributions meet through the native attention calculation and decoder. The implementation caches only branches whose input and entire subtree have no possible dependence on a varying feature. All outputs use the frozen model's original aggregation, repaired attention padding, and final pre-sigmoid affinity logit. Qualification includes an independent full native batch replay and ordinary recursive readout with simultaneous feature replacement.

## Interpreting a measurement

The common reference is the earlier, locked FEX1 fitting-event mean. At Level 2 the same vector applies independently to both events. Full reference, selected-coordinate replacement, and complement replacement preserve identity, timestamps, retrieval and batching. Signed measured removal is the original logit minus the logit after replacing the selected input values. A positive value means the observed values increased this logit relative to that reference intervention. Different events can use the same raw column with opposing signs. The two coordinate addresses remain distinct.

Data collection saves exact target, donor IDs, times, partner IDs and batch in cohort.csv. The contexts retain the retrieval tree, masks reconstructed by event ID, compact GRU inputs and original post-batch states. The per-seed qualification tables include the two route-gradient norms, actual recipient IDs and attention-slot counts. One selected recent commit sets the scope. Longer recurrent chains or arbitrary historical events would require tracing additional changed messages in later native groups. No semantic feature ground truth or equivalent natural text intervention is available for these targets.

## Looking up a measured explanation

From this experiment directory run the following for the first development query. Any completed query listed in cohort.csv may be supplied.

```bash
/home/chenruizhang/.conda/envs/TemGX/bin/python source/explain_query.py 126642 --seed 11 --level 2 --method ig16 --k 8
```

The CSV table contains the event IDs, timestamps, zero-based column addresses, both feature values, signed method scores, and individually measured signed replacements. The intervention summary goes to standard error, so redirecting standard output saves a clean table. Selection positions follow the locked explanation, including any subset-selection policy. The reported individual replacement is a separately measured comparator for gradient methods; for the ablation baseline it is the attribution score itself. Group effects are independently evaluated frozen-model outputs. Files are checked against their selection and score hashes before display.

## Running the explainer on an eligible query

The native inference CLI computes V1 scores even when the query has no saved attribution, selection or evaluation. For an eligible Wikipedia event ID, it reproduces the native prefix, identifies the relevant prior event(s) by the same rule, and qualifies the compact model against the complete native prediction at observed and reference inputs. For registered targets it can reuse the frozen compact context. It returns a JSON object with all signed feature scores grouped by historical event, each event total, the top k addressed cells and both input values. All feature IDs are zero-based. Reading an explanation requires no candidate-wise deletion or group fidelity evaluation.

```bash
/home/chenruizhang/.conda/envs/TemGX/bin/python source/explain_native.py 136954 --seed 11 --level 2 --k 8
```

The fresh and cached inference routes reproduced all 344 coordinates of the saved seed-11 V1 development explanation at query 126642 exactly. The fresh route also worked on query 136954, which has no FEX3 measured or cached context, with native parity within 1.78e−15 logit. Its use here is a software smoke test only. [Inference checks](contexts/inference_smoke.json)

## First chronological held-out example

At timestamp 2234406, the seed-11 model queried 2145 → 8412 (target event 135063) using the previous native batch's historical events 134936 and 135015. V1 ranked event 134936, column 64 first with score −0.10559; individually replacing its observed value 8.57836 with the fitting reference 0.22099 raised the logit by 0.10925. The second feature came from event 135015, column 81 (score +0.05265). Its individual replacement lowered the logit by 0.06724. Across the eight selected cells, five belonged to event 134936 and three to 135015. Joint replacement changed the original logit from 7.63763 to 7.68174, giving signed effect −0.04412. Keeping just these eight coordinates yielded 7.57555. The opposing signed responses explain why an unsigned count per event can obscure the functional interpretation. [Feature table](example_features.csv) · [Measured group intervention](example_feature_effects.json)

![Signed event-by-feature explanation for the first held-out target](figures/first_target_historical_features.png)
