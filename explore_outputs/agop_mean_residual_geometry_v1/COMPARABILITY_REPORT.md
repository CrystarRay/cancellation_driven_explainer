# Comparison scope

This diagnostic compares geometric subspaces on identical fit queries and
identical new held-out partner queries under the native graph-sum TGN. All
rank8 union controls and residual rank7 controls use equal dimension and equal
memory perturbation norms. Rank1 rows are separately interpreted as the
best-one-direction and mean-only diagnostics.

The earlier 95.14% result used another attention TGN, gradients through future
updates to initial memory, five older anchors, and a documented gradient
convention. This experiment uses native graph-sum, current memory, new anchors
and ordinary autograd. Percentages are not a direct improvement comparison.

The native event-selection cache averages context-masked gradients of one
query at candidate-only memory. Its exploratory statistics cannot be directly
identified with partner-averaged full-history geometry in this new experiment.
No selection outcomes are changed or used to choose the new cases.
