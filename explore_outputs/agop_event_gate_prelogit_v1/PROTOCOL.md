# Candidate: event retention gates to 172D pre-logit AGOP

Frozen before model measurements. User authorized a small trial of event-gate
input, 172D pre-logit output, joint selection, and real replay correction.
This is an exploratory feasibility diagnostic, not a novelty/SOTA claim.

## Anchor and scope

Current research: commit 6e411f16024d6a9c6bcf32188f6cf5de0239718b, with assets
read from the adjacent old-camel worktree. Native one-layer graph-sum TGN,
Wikipedia, 172D memory, frozen checkpoint SHA256
1227f396bc621a2d41f590c00b1a7b5578bcc5fdc6ac7a49dadbd2008160c5ef.
Do not train/change the host or older experiments. Use the first two cases in
each existing 142000/146000/150000 group, six reused cases in total; no fresh
holdout claim. Prior results for these cases exist, but this rule uses no scores.

Select eight events from each existing structural candidate support: include
the latest candidate incident to each target endpoint, then fill by recency.
Order the resulting pool by event ID. No LRP/gradient outcome enters pool
construction. Freeze all case IDs, event IDs, seeds and code hashes first.
This restricted eight-event pool changes the earlier comparison protocol.

## Exact binary semantics; explicit continuous extension

For a binary retention mask b, F(b) is full native TGN replay from ZERO memory
of just those retained events, preserving original 100-row batch boundaries;
neighbor reads are also filtered to retained events. All other history is
removed. The reference is the full-history prediction/state at the fixed
cutoff. Output r(b) is affinity_score.act, a 172D pre-logit vector. Probability
p(b) is a second output/control from the same native replay.

For a continuous gate a in [0,1]^8 define R(a)=E_{b~independent Bernoulli(a)}r(b),
the multilinear extension of REAL binary interventions. P(a)=E p(b), not
sigmoid(W E r(b)+bias). At binary gates these equal the corresponding native
replay exactly. This is a stochastic whole-event retention gate, not a
deterministic fractional GRU message gate and not a gradient through native
memory updates. It avoids falsely treating zeroed messages as deleted events.
It is exponential if evaluated exactly at arbitrary interior points; this
trial makes no scalable inference/cost claim.

At a binary context c, dR/da_e = r(c with bit e=1)-r(c with bit e=0). Thus
the exact derivative of this extension is obtained from paired native replays.
Contexts: all eight events plus all eight single-deletion contexts, nine in
total. Their derivatives require exactly 37 masks of cardinality 6,7,8.
No keep3 output is used for initial scoring or selection. All contexts and
directions use the same event-coordinate system and equal weights.

## Scoring and controls

Primary budget: keep exactly three of eight (56 possibilities).
For context c let J_c=dR/da and d_c=R(c)-r_full. For a proposed binary subset s,
score Q(s)=mean_c ||d_c+J_c(s-c)||^2. The quadratic term is the event AGOP
A=mean J_c^T J_c, with necessary linear/constant terms to account for different
contexts and the eight-event base offset from the full-history reference.
Do not silently use only (s-1)^T A(s-1) when the base/reference differ.

Prespecified methods:
- prelogit_joint: all nine contexts, full 8x8 matrix (primary).
- prelogit_single_context: all-eight context only.
- prelogit_diagonal: omit off-diagonal terms in each delta's quadratic term;
  retain the same offset and linear terms, using all nine contexts.
- probability_joint: same nine contexts and search, scalar probability output.
- recency: retain the three latest events.
- native_lrp_restricted: original stored native signed contributions, restricted
  to this pool without renormalization, exact-cardinality Bernoulli KL objective.
  This is a restricted-pool adaptation, not the original published protocol.
- random: exact average over all 56 possible retained sets, evaluation only.
- oracle: minimum actual probability error over all 56 sets, diagnostic only.

For each fitted method and recency/native-LRP, lock the initial set and seven
best one-swap alternatives according to its own surrogate (ties: event IDs).
After ALL six cases' initial selections are locked, evaluate these eight
sets and retain the one with minimum TRUE probability error; this is one
bounded replay correction round, not recursive RFM or an AGOP refit.
Random_search8 and random_search45 use fixed seeded distinct proposals (45 is
37 calibration replays + 8 correction replays). They use true outputs to
pick their best proposal. Report different setup costs, not just correction
budgets. No outcome-based method/context/rank tuning.

## Qualification and evaluation

Phase fit obtains only the 37 calibration masks; freeze the global selection
lock before evaluation obtains other masks. Then enumerate all 256 binary
histories for exact gate/finite-difference audit and oracle analysis. No
post-lock native outcome may alter initial scores or proposal lists.
Audit subset-table/calibration consistency, binary interpolation equality,
autograd versus paired-flip derivatives at the nine fitting contexts,
interior directional finite differences at two steps, checkpoint/source
hashes, target-time exclusion, original batch boundaries, cached reference
logit parity, and repeated native replay on fixed masks. Keep all failures.

Primary reported endpoint: absolute probability error to full-history target,
per case and equal-case mean. Also report absolute logit error, normalized
pre-logit distance, surrogate-versus-native error/rank association on keep3
sets, AGOP rank/spectrum, and reference-versus-eight-event base shift.
Six reused cases/shared checkpoint are insufficient for significance or
superiority; no p-values or test-based tuning. Full enumeration is an audit
cost, not charged as deployment work and not evidence of efficiency.

Budget: CPU only, one thread, <=20 minutes target execution, <=8GiB RSS,
no training, no additional dataset/model/target sweep. If runtime threatens
this bound, preserve partial results rather than changing case selection.
Save protocol, sources/case locks, calibration records, selections, all raw
native outputs, audits, comparison tables, report, runtime and limitations.
