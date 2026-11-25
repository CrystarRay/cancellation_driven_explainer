# Why the measured residual matters

Let d_b be the sparse change induced by an exchange at retained world x_b(S). If the logit gradient is L-Lipschitz on the interval traversed, the absolute error of the factual-slope exchange prediction is bounded by

‖∇f(x_b(S)) − ∇f(x)‖ ‖d_b‖ + (L/2) ‖d_b‖².

This follows by adding and subtracting the retained-world derivative in the first-order integral. It is a conditional local bound. For nonsmooth activations the integral along an absolutely continuous path remains available; crossing a kink can defeat a smooth local estimate. A surrogate that also estimates the incumbent logit carries an additional intercept error. Native evaluation sets that error to zero at the incumbent, while keeping slope mismatch. The maximum over the three absolute errors changes by at most the largest per-world error. Relinearizing at every retained mask tests whether slope drift dominates.

For n eligible coordinates, R references, k retained addresses and T rounds, computing all exchange scores costs O(T R k(n−k)), plus bounded initialization. Native execution costs one backward pass and O(R) baseline evaluations plus R times the number of hard-mask probes. Dense gradients and score tables require O(nR + Rk(n−k)) working storage alongside the native replay graph. Batched implementation materializes raw feature rows. Returning the best verified incumbent makes the measured in-panel loss nonincreasing with additional probes. There is no global optimum, reference-generalization or feature-necessity guarantee. The selection rule applies to differentiable predictors generally. Temporal machinery enters through historical replay and full-path derivatives.
