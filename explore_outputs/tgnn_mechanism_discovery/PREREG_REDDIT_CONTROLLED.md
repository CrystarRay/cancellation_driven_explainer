# Preregistration: Reddit controlled content–lag replication

Frozen: 2026-10-13, after the Reddit natural-boundary and component-patching
results, but before any Reddit controlled Edge x Time or permutation outcome.

## Purpose

Test whether the controlled content–lag behavior observed on Wikipedia also
appears in the independently trained Reddit TGAT checkpoint.

## Protocol

- Use the already frozen Reddit Batch-100 order and K=10.
- Apply the identical `controlled_subtree_experiment` implementation,
  full-K/equal-count eligibility rule, safe deletion panel, Edge x Time 2x2,
  three deterministic permutations, and algebraic gates.
- No outcome-dependent replacement of ineligible or failed cases.
- Report eligibility coverage and all component directions.

## Gates and outcomes

- Execution safety bound: 1e-5; separately report the count satisfying the
  original 2e-6 Wikipedia threshold.
- All joint-permutation and edge/inverse-time structural identities must remain
  inside the execution bound.
- Binding mismatch is considered replicated if its response-profile distance
  exceeds 1e-5 in a majority of eligible cases for each of reverse, cyclic,
  and seeded-random permutations.
- Edge, time, and joint donor effects are reported without requiring their
  Wikipedia magnitudes to match.

The experiment remains an activation-level diagnostic, not chronological
resampling, and Reddit node features are also all zero.
