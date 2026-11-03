# Verification implementation refinement

All80 external query selections (four variants x20) and240 budget selections
were locked before any exhaustive outcome array was read. Selection lock is
unchanged. The initial evaluation attempted full native embedding/update replay
for every distinct selected history, duplicating expensive embeddings unused by
the memory updater. It completed the first two cases (10+9 exact histories) and
was interrupted to remove redundant verification. Its source and output remain.

The completed audit replays every distinct selected history with the previously
qualified memory-update shortcut and native query forward, compares all MCTS
queried logits, and additionally uses the complete native replay for each
method's primary subset of the first fixed query. The parent already verified
60 complete native histories, exact batch boundaries and neighbor removal.

No selection, query, metric, outcome or algorithm changed. This refinement was
made after the locked preliminary mean scores had been viewed; it concerns only
the redundant validation implementation, not an outcome-dependent case filter.
