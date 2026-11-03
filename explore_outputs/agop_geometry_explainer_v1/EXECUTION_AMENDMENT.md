# Engineering amendment before geometry or selected-history outcomes

The first native-attribution attempt was stopped after exceeding the intended
16GiB working-set budget (observed RSS70.84GiB). It completed40 of60 queries;
all completed attribution files, the original runner, log and source lock are
preserved in native_memory_attempt/. No event-selection outcomes were computed.

Cause: native LRP produces large batched tensors, and stored per-record tensor
views can retain their full backing batch. Memoizing inactive nodes alone was
insufficient to bound memory. The replacement runner determines every update
record reached by the same depth5 backtraces using event structure, then calls
the unchanged native GRU/LRP for those records in chunks of16. It computes full
effective memory with the unchanged non-attribution update and supplies that
identical state to the original topology/decoder attribution call.

No attribution rule, candidate, depth, normalization, target, method or metric
changes. All requested records are retained. Qualification requires all60
candidate supports to match and per-event contributions for all40 completed
original cases to agree within1e-8, with logits within1e-10. State update checks
against complete native forward remain. This is bounded lazy evaluation of the
original attribution computation, not a new MemExplainer attribution method.

Original source files and runner remain unchanged. The current SOURCE_LOCK.json
adds bounded_trace.py and native_bounded_stage.py; the initial lock is preserved.
