# Execution and reproduction record

User request: run the previously absent external methods. Executed MemExplainer,
TempME and TGNNExplainer host adaptations, plus a separately labeled TGNN
KL-reward control. No backbone training or tracked repository changes.

Python: `/home/chenruizhang/.conda/envs/TemGX/bin/python`.
Environment: OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1,
PYTHONDONTWRITEBYTECODE=1; PYTHONHASHSEED=0 for MCTS/TempME.
CPU only; the NVIDIA driver was unavailable. Installed numba0.61.2 and
llvmlite0.44.0 into this experiment's `deps/`, leaving the shared environment
unchanged. Installation output is in dependencies.log.

The successful sequence (in a fresh sibling directory containing these scripts
and the local dependencies) is:

1. `prepare.py`
2. `tgnn.py`
3. `tempme.py`
4. `mem_host.py`
5. `qualify_mem.py`
6. `tgnn.py --reward kl`
7. `evaluate.py`
8. `report.py`
9. `finalize.py`

The scripts use existing immutable assets and the previous pilot cache. Some
writers intentionally refuse to overwrite completed artifacts. Reproduce in a
fresh sibling directory, not by deleting prior results. Source commits/hashes
and a94-file source archive are in EXTERNAL_SOURCES.json/external_sources.tar.gz.

Preserved engineering attempts:

- TGNN first import lacked its explicit source-root path; second attempt
  collided with an already-present e_idx column while renaming idx. Both failed
  before producing selections. Successful original-reward run is attempt3.
- Official MemExplainer strict loading initially lacked duplicate custom
  attention parameters. These were populated using its own projection-copy
  routine. Its unmodified architecture then failed forward parity.
- First host-adapter attempt used chunk-sized GRU updates, which changed the
  numerical GEMM path. Full-batch updates restored exact memory states.
- Second host-adapter attempt still used opposite neighbor padding placement;
  matching the host's right padding restored full-query forward parity.
- Third attempt preserved native outputs but failed contribution conservation
  under finite masked scores. Its20 diagnostic outputs remain in mem_attempt3.
  Double contribution ratios with the documented unmasked q/k normalization
  passed conservation; successful outputs are in mem/ (attempt4 log).
- Synthetic attention test initially used a tensor layout unsupported by an
  upstream `.view` call. It was rerun using the host's actual batch-first-then-
  permutation layout; all four cases passed. No selection code changed.
- An unnecessarily broad repeat of full native replay was interrupted after
  two fully checked cases. The completed audit is described precisely in
  AUDIT_SCOPE_AMENDMENT.md and EVALUATION_AUDIT.json. Selection locks did not
  change after viewing preliminary aggregate metrics.

Results and limits: REPORT.md and INTERPRETATION.md. All method/query/budget
rows, including weaker cases, are retained. No automated novelty or paper-level
superiority claim is made.
