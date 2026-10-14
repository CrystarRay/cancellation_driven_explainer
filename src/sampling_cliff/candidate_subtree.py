from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .schemas import TargetEvent


_VALID_COMPONENTS = frozenset(
    {
        "raw_node",
        "history_sequence",
        "history_edge_features",
        "history_time_encodings",
        "history_mask",
        "history_bundle",
    }
)


@dataclass(frozen=True)
class CandidateSubtreeState:
    side: str
    event_id: int
    root_slot: int
    node_id: int
    cutoff: float
    lower_event_ids: np.ndarray
    src: torch.Tensor
    seq: torch.Tensor
    seq_t: torch.Tensor
    seq_e: torch.Tensor
    mask: torch.Tensor
    local: torch.Tensor
    attention: torch.Tensor


@dataclass(frozen=True)
class CandidateSubtreeRun:
    logit: float
    state: CandidateSubtreeState
    lower_layer_call_count: int
    patch_count: int


def _root_node(target: TargetEvent, side: str) -> int:
    if side == "source":
        return target.source
    if side == "destination":
        return target.destination
    raise ValueError(f"Unknown root side: {side}")


def _sample(finder, node: int, cutoff: float, num_neighbors: int):
    return finder.get_temporal_neighbor(
        np.asarray([node], dtype=np.int64),
        np.asarray([cutoff], dtype=np.float64),
        num_neighbors=num_neighbors,
    )


def run_with_candidate_subtree(
    frozen_model,
    target: TargetEvent,
    *,
    neighbor_finder,
    side: str,
    focal_event_id: int,
    donor: CandidateSubtreeState | None = None,
    components=frozenset(),
) -> CandidateSubtreeRun:
    """Trace or patch the lower-layer representation of one root neighbor.

    The implementation is intentionally restricted to the frozen two-layer,
    batch-size-one TGAT used by this study. At layer zero the root-side call
    sequence is: root row, root-neighbor batch; then the same two calls for the
    other prediction endpoint.
    """

    components = frozenset(components)
    unknown = components - _VALID_COMPONENTS
    if unknown:
        raise ValueError(f"Unknown subtree components: {sorted(unknown)}")
    if components and donor is None:
        raise ValueError("A donor subtree state is required for patching")
    if frozen_model.num_layers != 2:
        raise ValueError("Candidate subtree tracing currently requires exactly two TGAT layers")

    root_nodes, root_events, root_times = _sample(
        neighbor_finder,
        _root_node(target, side),
        target.timestamp,
        frozen_model.num_neighbors,
    )
    matches = np.flatnonzero(root_events[0] == int(focal_event_id))
    if len(matches) != 1:
        raise ValueError(
            f"Expected focal event {focal_event_id} exactly once in {side} root window; "
            f"found {len(matches)}"
        )
    root_slot = int(matches[0])
    node_id = int(root_nodes[0, root_slot])
    cutoff = float(root_times[0, root_slot])
    _, lower_events, _ = _sample(
        neighbor_finder, node_id, cutoff, frozen_model.num_neighbors
    )

    model = frozen_model.model
    lower_module = model.attn_model_list[0]
    selected_call_index = 1 if side == "source" else 3
    call_count = 0
    patch_count = 0
    captured_inputs = None
    captured_output = None
    selected_batch_size = None

    def pre_hook(_module, args):
        nonlocal call_count, patch_count, captured_inputs, selected_batch_size
        current_index = call_count
        call_count += 1
        if current_index != selected_call_index:
            return None
        if len(args) != 6:
            raise RuntimeError(f"Unexpected lower AttnModel input count: {len(args)}")
        src, src_t, seq, seq_t, seq_e, mask = args
        selected_batch_size = int(src.shape[0])
        if selected_batch_size != frozen_model.num_neighbors:
            raise RuntimeError(
                f"Expected candidate subtree batch size {frozen_model.num_neighbors}; "
                f"got {selected_batch_size}"
            )
        if components:
            src = src.clone()
            seq = seq.clone()
            seq_t = seq_t.clone()
            seq_e = seq_e.clone()
            mask = mask.clone()
            if "raw_node" in components:
                src[root_slot].copy_(donor.src.to(device=src.device, dtype=src.dtype))
            if "history_sequence" in components or "history_bundle" in components:
                seq[root_slot].copy_(donor.seq.to(device=seq.device, dtype=seq.dtype))
            if "history_time_encodings" in components or "history_bundle" in components:
                seq_t[root_slot].copy_(
                    donor.seq_t.to(device=seq_t.device, dtype=seq_t.dtype)
                )
            if "history_edge_features" in components or "history_bundle" in components:
                seq_e[root_slot].copy_(
                    donor.seq_e.to(device=seq_e.device, dtype=seq_e.dtype)
                )
            if "history_mask" in components or "history_bundle" in components:
                mask[root_slot].copy_(
                    donor.mask.to(device=mask.device, dtype=mask.dtype)
                )
            patch_count += 1
        captured_inputs = tuple(
            value.detach().cpu().clone()
            for value in (
                src[root_slot],
                seq[root_slot],
                seq_t[root_slot],
                seq_e[root_slot],
                mask[root_slot],
            )
        )
        return src, src_t, seq, seq_t, seq_e, mask

    def post_hook(_module, _args, output):
        nonlocal captured_output
        if call_count - 1 != selected_call_index:
            return
        local, attention = output
        if selected_batch_size is None:
            raise RuntimeError("Lower-layer batch size was not captured")
        attention = attention.reshape(
            model.n_head, selected_batch_size, frozen_model.num_neighbors
        )
        captured_output = (
            local[root_slot].detach().cpu().clone(),
            attention[:, root_slot, :].detach().cpu().clone(),
        )

    pre_handle = lower_module.register_forward_pre_hook(pre_hook)
    post_handle = lower_module.register_forward_hook(post_hook)
    original_finder = model.ngh_finder
    model.ngh_finder = neighbor_finder
    try:
        with torch.no_grad():
            value = model.get_prob(
                np.asarray([target.source], dtype=np.int64),
                np.asarray([target.destination], dtype=np.int64),
                np.asarray([target.timestamp], dtype=np.float64),
                logit=True,
            )
    finally:
        model.ngh_finder = original_finder
        pre_handle.remove()
        post_handle.remove()

    if call_count != 4:
        raise RuntimeError(f"Expected four lower-layer attention calls; got {call_count}")
    if captured_inputs is None or captured_output is None:
        raise RuntimeError(f"Failed to capture the {side} candidate subtree")
    expected_patch_count = int(bool(components))
    if patch_count != expected_patch_count:
        raise RuntimeError(
            f"Expected {expected_patch_count} subtree patches; got {patch_count}"
        )
    src, seq, seq_t, seq_e, mask = captured_inputs
    local, attention = captured_output
    state = CandidateSubtreeState(
        side=side,
        event_id=int(focal_event_id),
        root_slot=root_slot,
        node_id=node_id,
        cutoff=cutoff,
        lower_event_ids=lower_events.copy(),
        src=src,
        seq=seq,
        seq_t=seq_t,
        seq_e=seq_e,
        mask=mask,
        local=local,
        attention=attention,
    )
    return CandidateSubtreeRun(
        logit=float(value[0].detach().cpu().item()),
        state=state,
        lower_layer_call_count=call_count,
        patch_count=patch_count,
    )
