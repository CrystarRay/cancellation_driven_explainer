# Execution notes

- Python AST and shell syntax checks passed. Six existing exact-route scientific
  tests passed using the repository's function-test convention. An initial
  unittest discovery found zero tests (not counted as verification); pytest is
  absent, so the six functions were invoked directly without installing packages.
- Initial Slurm submission with `--mem=6G` was rejected before creating a job:
  the styx scheduler advertises only 1 MB configured memory despite available
  physical memory. Resubmitted using the existing project's convention without
  a memory request; one CPU, 30-minute wall-time cap. No scientific run or data
  selection occurred during the rejected submission.
- Job 26599 failed before new scores or plan creation: the old selector's
  prechosen endpoint representatives had zero remaining Wikipedia contexts.
  All failed sources, protocol and log are preserved in attempt0/. Structural
  inventory 26600 examines unused endpoint sides before hash-priority choice;
  no forward inference is used for the inventory. No sample was selected using
  cancellation or outcome values. See the explicit protocol amendment.
- Inventory 26600 completed: 62 unused Wikipedia contexts, 3,756 Reddit. Using
  the first 60 per dataset, final job 26601 completed all phases in 3m01s.
  Audit PASS; scientific gate NOT MET. All jobs ended. Full accounting is saved
  in job_accounting.txt and execution.json. No model training was performed.
