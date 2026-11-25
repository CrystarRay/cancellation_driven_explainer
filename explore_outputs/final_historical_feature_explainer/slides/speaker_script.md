# Speaker script

Allow about 11–13 minutes. The numbered headings follow the slides. “Logit” means the model's score before conversion to a probability. Read lower retention errors as better.

## 1. Efficient Historical Feature Explanation for Temporal Graph Neural Networks via Reference-Local Search

Imagine a model predicting whether two users will interact. We can inspect the score it gives today. The harder question is which details of earlier interactions are enough to preserve that score. For this project, we can keep only a few individual input values. We developed a search method called P6 and evaluated the frozen version against attribution methods and native subset searches. I’ll show a case where it works well and a case where the conclusion changes with the reference.

## 2. A historical feature has an address

Here is an actual input from Wikipedia. Event 136203 occurred before our target link. Coordinate 14 at that event had value 1.9533. One replacement we can use is its historical fitting mean, about minus 0.125. An address tells us exactly what to change. The coordinate index alone doesn't identify the event, and the event alone doesn't identify the coordinate. In this example we select eight such pairs from 1,152 eligible addresses. We’ll come back to which eight the model returned.

## 3. An edit must travel through the model's history

A temporal graph is a sequence of interactions with timestamps. On Wikipedia, the model writes messages into memory. Replacing an old value can change a message, a later memory update and eventually the link score. We preserve the original update batches. The Reddit model instead attends to temporal neighbors. An earlier feature can reach the prediction through those attention computations. In both cases, we make the edit at the original input, leave the timestamps in place, and replay the affected history with frozen weights.

## 4. Keep a set, then measure the prediction

Read the equation from the inside out. The model originally gives a score called y. We keep the selected features, replace the remaining eligible values with one reference, and score the same query again. The absolute difference says how much the prediction moved. We repeat this three times and average the three errors. Zero would mean perfect retention across the selection panel. We also do the reverse experiment: replace only the selected features. That tests how much their removal weakens the original predicted class. These two experiments answer different questions.

## 5. Credit assignment and sparse selection

Integrated Gradients follows the path from a reference input to the actual input. It credits each feature along that path. A Shapley-style explanation instead asks how much a feature adds when it joins different coalitions. The feature Owen version respects the groups of coordinates belonging to the same historical event. Neither definition promises that the highest credits form the best set of eight. So we evaluate each ranking directly, then give it an objective-matched search that can improve its starting set. The time and model calls for acquiring those credits still count.

## 6. Estimate effects where restoration begins

If we keep eight of 1,152 features, we replace 1,144. That suggests starting the calculation at an all-replaced history. In the drawing, the dashed tangent gives the slope at that starting point. Multiply the slope by the distance from the replacement value to the original feature value. That gives a signed, first-order estimate of what restoring that coordinate contributes. The target on the right is how far the all-replaced score is from the factual score. We do this for the fitting mean and two empirical donors. The drawing is conceptual. The actual function can curve away from its tangent.

## 7. Let native measurements guide the swaps

First we rank by the absolute fitting-mean credits. Then we balance the signs by swapping features in the cheap linear approximation, trying to reduce the largest predicted residual across the three references. We replay that starting set. Now we have a measured error for each reference. To predict a swap, start at that measured residual, add the incoming feature's credit, and subtract the outgoing one. The gradients stay fixed. We consider single swaps and a bounded list of double swaps, then pay to replay just two proposed sets in each of two rounds. We return the measured set with the smallest average error.

## 8. Eight coordinates preserve one Wikipedia prediction

Back to our example. The eight selected values come from three different historical events. The bar for coordinate 14 of event 136203 is about plus 0.029. That's its estimated local credit at the fitting mean. A negative credit can also help balance the set. Look at the exact errors on the right. The balanced start missed the factual logit by about 0.020 on average. The first search round brought that down to 0.01129, and the second to 0.01101. A double swap in that last round scored worse than the winning single swap. The replay decided. We then fixed the mask for verification.

## 9. 512 paired settings across 32 links

Every method sees the same feature addresses for a given link. We vary the width and keep four, eight, sixteen or thirty-two coordinates. Wikipedia adds three predictor seeds, while Reddit has one frozen checkpoint. Multiplying those factors gives 512 settings but only 32 target links. We keep observations from the same link together when estimating uncertainty. The principal benchmark is retrospective: P6 was already frozen and tested on these links before the missing baselines were completed. A separate four-link-per-dataset prospective check is reported separately in the paper.

## 10. Lower in-panel error than feature Owen plus search

This was the primary comparison. On Wikipedia, P6 achieved roughly 0.027 error versus 0.030 for Owen plus search. That's a small absolute difference, and all sixteen link averages favored P6. On Reddit the difference was larger, about 0.262 versus 0.360, with fifteen of sixteen link averages favoring P6. Both adjusted intervals lie below zero. We used a pinned author feature solver adapted to our fixed historical feature game. This establishes a result about selecting sparse subsets on these predictors. It doesn't establish greater accuracy at estimating Owen values.

## 11. At high width, forward greedy leads on Reddit

Follow a line from left to right. The pool grows from six to twelve events while the explanation sizes stay fixed. More values are replaced, so this changes the intervention itself as well as the search space. Across widths, P6 beat P2 and P4 on fitting-panel retention. On Reddit, though, forward greedy delivered the best mean error, about 0.221 compared with 0.262 for P6. Greedy obtains extra information by replaying every legal addition. For this dataset, that expense bought a measurable quality improvement.

## 12. What does one explanation cost?

Lower and farther left means smaller error and less time. The time axis is logarithmic. We charge historical preparation as well as selection and verification. P6 took about nine seconds per Wikipedia explanation under this accounting. Owen plus search took about 524. The corresponding Reddit times were about two and a half seconds and 127 seconds. P6's 18 selection worlds consist of three all-replaced inputs, three evaluations of the starting set, and twelve evaluations of four proposed masks. The first three share one backward call. After selection, we account separately for 22 verification worlds. One backward call and one forward world have different costs.

## 13. What happened when we removed components?

Here we leave the main test cohort and look at the separate pruning links. Bars to the right show a rise in error after a component was removed. Replacing the measured residual with a static prediction hurt both datasets. Using only the magnitude-ranked start also hurt, especially on Reddit. The factual gradient is an interesting exception: it helped on Wikipedia and hurt on Reddit. Our removal rule required preserving both panel and withheld-donor quality on both datasets. No final deletion passed. The previous development step had already removed a second starting proposal.

## 14. A subset can fit its three reference values

The teal points show the selection panel. The orange diamonds use the same selected features with eight withheld donors. On Reddit, P2 transferred better than P6. In one illustrative Reddit case, P6's error went from 0.035 on the panel to 1.356 on the withheld donors. The direction of the comparison with Owen plus search reversed. P6 also produced less signed Reddit suppression on average than that comparator. Preserving a prediction under the three specified replacements gives us one precise kind of explanation. It gives no guarantee for every plausible replacement or for feature removal.

## 15. Native feedback makes a small search budget useful

The contribution is a working explainer for a concrete question: which few original historical coordinates preserve a particular model score under specified replacements? Gradients at three replacement histories propose an initial answer. Measured replay decides which exchanges to keep. That combination beat a strong Owen-guided search on the registered retention endpoint with substantially fewer evaluations. If the priority is maximum Reddit fitting-panel fidelity at high cost, forward greedy did better. If it is transfer to new Reddit donors, P2 did better. Those distinctions define where this project gives a useful answer.
