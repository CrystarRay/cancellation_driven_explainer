# Scientific change log

- User clarified that "diff AGOP" means the difference between two matrices,
  rather than comparing different estimators. This is a newly authorized
  candidate rule, separate from the original quadratic AGOP selector.
- Use greedy full-reference Frobenius preservation, with diagonal-greedy
  ablation and leave-one-event ranking. The full-reference convention and all
  comparison settings are frozen in `PROTOCOL.md` before selector execution.
- Retained-history gradients include the chain-rule retention factor. Deleted
  coordinates remain present but have zero derivatives, avoiding comparisons
  between matrices with incompatible event coordinates.
- Reuse the original targets, contexts and native outputs. This is explicitly
  development, not independent validation. No model/data modifications, new
  training, native subset search or source-literature novelty claim.
- Compare the primary candidate with fixed previous baselines and the diagonal
  ablation. A better-scoring auxiliary rule cannot replace it after results.
- Unit checks validate analytic masked derivatives and an indefinite matrix
  difference. The greedy-reference check includes a case where selecting against
  the current matrix would differ from selecting against the original matrix.
- Parent artifacts and scripts are hashed in the new lock. Recomputed full
  matrices must reproduce the original cached AGOP before selection.
- Native replay and summary arithmetic checks are required before reporting
  outcomes. All outcomes, including a failed development signal, are retained.
