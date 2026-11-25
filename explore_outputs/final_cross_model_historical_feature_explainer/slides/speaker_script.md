# Speaker script

## 1. Reference-local historical feature explanation

A temporal graph records interactions over time. Our model gives a score to a possible next link. We asked whether a few numbers from earlier interactions can preserve that score. We kept the explainer fixed and tested it on two architectures. A third dataset gave us a way to test the boundaries of the result.

## 2. An explanation has a historical address

Take Wikipedia query 134346. The frozen model gives it a logit of about 5.97. We allowed eight coordinates out of 1,152. One selected input was coordinate five from event 134341. Its observed value was about 2.09 and its replacement value was about minus 0.06. This is a real entry in the model input. The coordinate number alone does not tell us what word a person wrote.

## 3. Two paths from an old input to today's score

In TGN an event can produce a message, which updates a node’s memory. A later interaction can read that memory. TGAT uses attention to combine earlier time-stamped neighbors. Replacing a past value must affect every later computation that depends on it. We checked each architecture against its original forward operations.

## 4. Six settings answer two kinds of question

Wikipedia and Reddit supply interaction vectors with 172 coordinates. We used their released model inputs. The CollegeMsg file lists only who messaged whom and when. For that dataset we computed eight activity measures, including the sender’s earlier message count. We trained two predictors on those channels. Replacing a computed count asks how the predictor uses that channel while the messages remain fixed.

## 5. Attribution and subset selection

An attribution method assigns credit. Integrated Gradients accumulates local rates of change on a path. Owen credits average what an input adds under an ordering of event groups and features. Our question concerns a set of exactly k inputs working together. To make the comparison fair, we tested attribution rankings directly and let each of several rankings initialize the same native search.

## 6. Start where most coordinates will be replaced

For each of three replacements we start with every eligible feature set to its reference value. The derivative tells us how the score changes if we begin to restore one coordinate. Multiplying by the distance back to its observed value gives a signed estimate. On our Wikipedia example, the estimate for event 134341, coordinate five, was about plus 0.27. That is a local approximation. We still have to run the model to find the actual effect of a set.

## 7. Balance signed effects before native replay

There is a target for each reference history: the difference between its score and the factual score. We start with the strongest fitting-mean magnitudes. A cheap search exchanges features so their signed contributions better match the three targets. A large negative and a large positive contribution can cancel, so choosing the largest magnitudes alone can miss a better set.

## 8. Measure the error, then propose an exchange

We now run each retained history through the native model. Suppose its score is too high. We use that measured excess as the starting point for the next exchange prediction. A swap removes one estimated contribution and adds another. The search also considers a short list of two-feature swaps. It tests only two new proposals per round and returns the best measured set.

## 9. Freeze the mask before asking about donors

The selector sees only the fitting game. We lock its addresses before evaluating eight other donor vectors. Keeping the addresses tests whether they suffice to reconstruct the prediction. Removing them tests whether the prediction weakens. A model can pass the first test without passing the second. That is why both appear in the results.

## 10. Compare the same links and feature addresses

We picked 24 new target links in chronological windows on each dataset. A Wikipedia link has exactly the same enrolled historical inputs in both architectures. Repeated feature budgets, donors and checkpoint seeds do not make a link independent again. We therefore compute differences within each link before resampling, and repeat the analysis with neighboring windows grouped together.

## 11. The fitting-panel gain repeats in four raw settings

The comparison on this slide is against a factual-gradient initializer with native search. Wikipedia TGN improved by about eleven percent and Wikipedia TGAT by twenty-one. Reddit TGN improved by nine percent and Reddit TGAT by twenty. The paired intervals and the block analysis agree in direction. On UCI TGAT the gradient-search baseline was better. On UCI TGN the difference was inconclusive.

## 12. Count the backward pass and the replay

The green point represents P6. Lower and farther left means lower fitting error and less online time within that panel. The orange point shows the adapted author solver with the same subset-search wrapper used for other rankings. P6 evaluates eighteen selection histories, including three differentiated inputs in one backward call. Verification evaluates twenty-two more. A cold process must also load the model and prepare the history. The report separates these costs because an interactive first explanation and a service handling many queries face different latencies.

## 13. What stronger competitors tell us

Feature Owen has to acquire coalition values before guided search can start. A fair comparison charges that cost and identifies the author-solver adaptation. Greedy has a different strength: it directly measures every legal next edit. On the two prespecified high-cap links in each setting it achieved lower mean fitting error than P6. Some raw paths used over a hundred thousand worlds. A two-link experiment tells us a stronger solution can exist, but it cannot establish a population-wide win.

The comparable full-cohort supplemental result is recorded in the report for all six settings. On the four original-input settings, the paired comparison against Owen with search gives 4 supported P6 wins and 0 supported P6 losses. The 8/192 solver uses fixed topology and time. This extension was run after we saw the primary comparison.

## 14. Held-out reference values change the answer

These are the eight donor errors for a deliberately selected failure case. On this Reddit TGAT query P6’s mean was about 1.34, compared with 0.92 for P2. More generally, none of the four raw settings showed a supported P6 advantage over the primary comparator on withheld donors. A precise reconstruction on three fitting values has limited force when the definition of a missing value changes.

## 15. A scoped result across two model families

This project delivers a callable explainer, actual historical addresses and reproducible native verification. Reference-local search improved sparse retention against a strong search baseline on both raw datasets and both architectures. The UCI result shows where the conclusion stops. The most useful distinction for an application is whether it needs a small error under specified replacements, transfer to new donors, or suppression of the original prediction. These are different requirements.
