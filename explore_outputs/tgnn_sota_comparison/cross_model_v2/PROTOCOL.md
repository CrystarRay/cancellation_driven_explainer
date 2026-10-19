# Candidate v2: budget distribution across deletion cardinalities

Reason for a new bounded outer-loop candidate: development results show v1
surrogate failure and large candidate pools (N=121..207), for which exhaustive
pair extensions exhaust the 50k set budget at early cardinalities. The corrected
v1 development means remain below QIEA for TGN Wikipedia and both Reddit cells.
This v2 is motivated by development diagnostics BEFORE reading v1 confirmation
means, per-case results, or comparison reports. It does not replace the frozen
v1 candidate, its target lock, or any results. v1's complete report is retained.

Same four cells, all same native assets, protocols, datasets, deletion cap and
500 total native full-query limit. Change ONE element: combination search budget
allocation. Retain full original greedy path. Per cardinality split remaining
50k budget equally among remaining sizes; additions receive 60% of that stage
quota, swaps use the remainder. Use every single addition from previous beam4.
For pair additions and swaps, use all remaining events if <=32; otherwise union
of top6 directional singleton effects and top6 absolute singleton effects,
filled to12 in directional order. This retains candidates from both signs.
Prioritize excess proposals by summed singleton effects, deterministic ties.
All original top attention/readout and native correction/refinement unchanged.
The correction phase retains its additional 10k surrogate budget and 500 total
native full-query ceiling. No baseline's chosen sets/scores are used as proposals.

Run development10 first in all cells; retain v2 regardless of outcome. Then
compare on the SAME previously frozen confirmation10, with v1 alongside it.
No new target draws and no confirmation-dependent changes. This comparison of
multiple versions is exploratory; any choosing the best method by confirmation
results invalidates treating that chosen result as untouched confirmation.
Do not hide v1 or call a v2 win stable SOTA superiority. No more candidates in
this extension; fresh native replay of all v2 reported selections is required.
