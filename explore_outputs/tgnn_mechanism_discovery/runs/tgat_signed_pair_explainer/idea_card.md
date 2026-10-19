# Candidate idea: calibrated signed interaction for pair explanations

Task: factual retention and counterfactual removal of two visible historical
events in a fixed six-event pool for frozen TGAT Wikipedia/Reddit predictions.
Existing model/path evidence: opposite historical readouts, functional
cancellation, scale and history representation contributions. A one-layer
local deletion response can make pair interactions visible without 15 native
pair queries. Calibrate the surrogate with six exact single-event scores, then
search pairs using a top-layer interaction correction. Compare to additive
single-event explanation at equal native-singleton budget and to an offline
native pair oracle. Source/evaluation references: QIEA-TGX AAAI2026 and
TempME NeurIPS2023; neither published score is directly comparable to this
bounded six-event/no-backfill pilot. Main risk: overlapping local deletions
make one-layer response superposition inaccurate; positive and negative
interactions may not predict query-level fidelity. Stop on failed identities,
retain all unfavorable outcome/gate results.
