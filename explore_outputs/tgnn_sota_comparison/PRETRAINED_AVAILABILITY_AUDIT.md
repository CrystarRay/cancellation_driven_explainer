# TGNNSHAP pretrained checkpoint availability

Checked 2026-10-17 after researcher requested preferential reuse of pretrained
weights. No compatible author-provided backbone checkpoint was found in the
public sources checked. This is an availability finding, not proof that the
authors have no private checkpoints.

- GitHub API main tree, untruncated, commit
  `0d9bbb0236ac19cb3ba2541f6745f074d45ddf1d`: Saved_models contains only .gitkeep.
- Branches: main only. Releases and tags: empty. Saved_models path history:
  initial commit only (`2de02e94af8836ab03a11c4c2847da6e9a845c4e`).
- Official README instructs training the model before creating explanations.
  Its Zenodo link is a dataset resource, not a model checkpoint release.
- The paper's reproducibility section links the code repository; no separate
  pretrained-weight download was found there or in bounded targeted searches.
- The repository bundles QIEA-TGX TGAT/TGN and navigator checkpoints under
  Explainers/External/QIEATGX. These are not checkpoints of the host's modified
  DyGLib backbone. Read-only weights_only inspection of the Wikipedia TGAT file
  found 28 keys, versus 24 in the native trained state, with zero exact matching
  keys. Source inspection also shows different attention/merge/projector and
  prediction-head structures. They are not directly loadable into this host;
  no silent architecture substitution or weight conversion was performed.

Sources: https://github.com/ds-jrg/TGNNSHAP ;
https://github.com/ds-jrg/TGNNSHAP/releases ;
https://api.github.com/repos/ds-jrg/TGNNSHAP/git/trees/main?recursive=1 ;
https://arxiv.org/html/2604.24078 ; https://zenodo.org/records/7213796 .

Operational decision: preserve researcher preference to use a compatible
pretrained checkpoint when available. Current native backbone training26532
and its dependent explanation/audit jobs26535/26536 continue; this check did
not discover a replacement or authorize an unrelated architecture change.
The trained TGAT checkpoint is intended to be shared by all compared methods.
