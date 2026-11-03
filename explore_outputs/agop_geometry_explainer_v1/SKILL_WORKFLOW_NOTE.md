# Research workflow tooling

Applied ai-research-explore's bounded candidate, frozen anchor, source mapping,
fair comparison and audit requirements in this existing isolated worktree.
deep-learning-pytorch and karpathy-guidelines govern model handling and minimal
local code. No additional agent delegation or external service is used.

The orchestrate_explore.py helper is installed and its deterministic variant
normalization utility is used for VARIANT_SPEC.json. Its optional shared bundle
writer is unavailable: write_outputs.py points to a missing
/home/chenruizhang/.codex/shared/scripts/write_explore_bundle.py.
The CLI failure is retained in skill_writer_check.log. Required artifacts are
therefore written by this experiment's local deterministic scripts. This tooling
limitation does not change the experiment or require additional user approval.

The user explicitly authorized the complete60-case comparison. No generic
orchestrator short-run-only stopping rule is used to leave that work unfinished.
