# Question
Does task training change conditional readout direction, packet magnitude, or
historical responses in a way that contributes to stronger cancellation?

Anchor: existing controlled early training, all original locks/weights/gates.
Candidate: finite three-factor conditional hybrids plus full nonlinear two-block
activation swaps. Cost: two bounded CPU dataset jobs, no new model training.
Sources: origin experiment.py and cancellation_geometry/effective_weights,
exact_cancellation/route_inputs/native hooks, cancellation_channels/native_score.
Primary risk: effective coefficients are state conditional; native module swaps
do not isolate angular changes. Report both levels separately, no unique causal
training explanation. Case reuse is explicit; all-order effects avoid choosing
an attribution order after observing results.
