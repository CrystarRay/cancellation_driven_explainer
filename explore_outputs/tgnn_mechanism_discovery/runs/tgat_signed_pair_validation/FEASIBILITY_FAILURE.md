# Pre-outcome all60-target feasibility failure

The fixed all60 protocol in `PREREG_TGAT_SIGNED_PAIR_VALIDATION.md` required
six distinct visible one-hop events for every remaining target; it explicitly
specified failure without replacement otherwise. The input-only prepare command
failed before creating any validation lock, selection or pair-outcome file:
Wikipedia target event17069 has fewer than six candidates. A read-only count
of the same remaining target lists found59/60 eligible Wikipedia and60/60
eligible Reddit. The failed program/protocol/trace are preserved. This attempt
cannot be counted as a passed all60 validation. A new, separately frozen
eligible-target study must disclose the missing target and coverage.
