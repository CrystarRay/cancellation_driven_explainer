from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet

import numpy as np
import torch

from .schemas import TargetEvent


_VALID_COMPONENTS = frozenset(
    {
        "neighbor_representation",
        "edge_feature",
        "time_encoding",
        "root_query",
        "attention_weights",
        "projected_query",
        "candidate_key",
        "candidate_value",
        "attention_residual",
        "merger_root_state",
    }
)


@dataclass(frozen=True)
class RootAttentionState:
    """Inputs and outputs at one side's top-layer TGAT attention call."""

    side: str
    event_ids: np.ndarray
    neighbor_nodes: np.ndarray
    event_times: np.ndarray
    src: torch.Tensor
    src_t: torch.Tensor
    seq: torch.Tensor
    seq_t: torch.Tensor
    seq_e: torch.Tensor
    mask: torch.Tensor
    local: torch.Tensor
    attention: torch.Tensor

    def slot(self, event_id: int) -> int:
        matches = np.flatnonzero(self.event_ids[0] == int(event_id))
        if len(matches) != 1:
            raise ValueError(
                f"Expected event {event_id} exactly once in {self.side} root sample; "
                f"found {len(matches)}"
            )
        return int(matches[0])


@dataclass(frozen=True)
class RootAttentionRun:
    logit: float
    state: RootAttentionState
    top_layer_call_count: int
    patch_count: int


def _root_sample(finder, target: TargetEvent, side: str, num_neighbors: int):
    if side == "source":
        node = target.source
    elif side == "destination":
        node = target.destination
    else:
        raise ValueError(f"Unknown root side: {side}")
    nodes, events, times = finder.get_temporal_neighbor(
        np.asarray([node], dtype=np.int64),
        np.asarray([target.timestamp], dtype=np.float64),
        num_neighbors=num_neighbors,
    )
    return nodes.copy(), events.copy(), times.copy()


def run_with_root_attention(
    frozen_model,
    target: TargetEvent,
    *,
    neighbor_finder,
    side: str,
    donor: RootAttentionState | None = None,
    donor_event_id: int | None = None,
    recipient_event_id: int | None = None,
    components: FrozenSet[str] = frozenset(),
) -> RootAttentionRun:
    """Trace or patch one top-layer root-attention call during ``get_prob``.

    This intentionally patches only the direct inputs to the top attention layer.
    In particular, ``time_encoding`` is the root-to-event lag encoding, not the
    history used recursively to construct the event representation.
    """

    components = frozenset(components)
    unknown = components - _VALID_COMPONENTS
    if unknown:
        raise ValueError(f"Unknown patch components: {sorted(unknown)}")
    patching_token = bool(components & {
        "neighbor_representation", "edge_feature", "time_encoding",
        "attention_weights", "candidate_key", "candidate_value",
    })
    if components and donor is None:
        raise ValueError("A donor state is required when components are patched")
    if patching_token and (donor_event_id is None or recipient_event_id is None):
        raise ValueError("Token patches require donor and recipient event IDs")
    if donor is not None and donor.side != side:
        raise ValueError(f"Donor side {donor.side} does not match recipient side {side}")

    model = frozen_model.model
    if frozen_model.num_layers <= 0:
        raise ValueError("Root attention tracing requires at least one TGAT layer")
    if next(model.parameters()).device.type != frozen_model.device.type:
        raise RuntimeError("Frozen model device metadata is inconsistent")

    root_nodes, root_events, root_times = _root_sample(
        neighbor_finder, target, side, frozen_model.num_neighbors
    )
    recipient_slot = None
    donor_slot = None
    if patching_token:
        matches = np.flatnonzero(root_events[0] == int(recipient_event_id))
        if len(matches) != 1:
            raise ValueError(
                f"Expected recipient event {recipient_event_id} exactly once; found {len(matches)}"
            )
        recipient_slot = int(matches[0])
        donor_slot = donor.slot(int(donor_event_id))

    aligned_attention = None
    if "attention_weights" in components:
        if donor.attention.ndim != 2:
            raise RuntimeError("Attention patching currently requires batch size one")
        aligned_attention = torch.zeros_like(donor.attention)
        for recipient_index, event_id in enumerate(root_events[0]):
            if event_id == 0:
                continue
            source_event_id = (
                int(donor_event_id)
                if int(event_id) == int(recipient_event_id)
                else int(event_id)
            )
            source_index = donor.slot(source_event_id)
            aligned_attention[:, recipient_index] = donor.attention[:, source_index]
        if not torch.allclose(
            aligned_attention.sum(dim=1),
            donor.attention.sum(dim=1),
            atol=1e-6,
            rtol=0.0,
        ):
            raise RuntimeError("Event-aligned attention patch does not preserve head mass")

    call_count = 0
    patch_count = 0
    attention_call_count = 0
    attention_patch_count = 0
    captured_inputs = None
    captured_output = None
    side_index = 0 if side == "source" else 1

    def pre_hook(_module, args):
        nonlocal call_count, patch_count, captured_inputs
        current_index = call_count
        call_count += 1
        if current_index != side_index:
            return None
        if len(args) != 6:
            raise RuntimeError(f"Unexpected AttnModel input count: {len(args)}")
        src, src_t, seq, seq_t, seq_e, mask = args
        if src.shape[0] != 1:
            raise RuntimeError("Component patching currently requires batch size one")
        if components:
            src = src.clone()
            seq = seq.clone()
            seq_t = seq_t.clone()
            seq_e = seq_e.clone()
            if "root_query" in components:
                if src.shape != donor.src.shape:
                    raise RuntimeError("Donor and recipient root-query shapes differ")
                src.copy_(donor.src.to(device=src.device, dtype=src.dtype))
            if "neighbor_representation" in components:
                seq[:, recipient_slot, :].copy_(
                    donor.seq[:, donor_slot, :].to(device=seq.device, dtype=seq.dtype)
                )
            if "edge_feature" in components:
                seq_e[:, recipient_slot, :].copy_(
                    donor.seq_e[:, donor_slot, :].to(device=seq_e.device, dtype=seq_e.dtype)
                )
            if "time_encoding" in components:
                seq_t[:, recipient_slot, :].copy_(
                    donor.seq_t[:, donor_slot, :].to(device=seq_t.device, dtype=seq_t.dtype)
                )
            patch_count += 1
        captured_inputs = tuple(
            value.detach().cpu().clone()
            for value in (src, src_t, seq, seq_t, seq_e, mask)
        )
        return src, src_t, seq, seq_t, seq_e, mask

    def post_hook(_module, _args, output):
        nonlocal captured_output
        # The hook is shared by source and destination root calls. The most
        # recent pre-hook increment identifies the call whose output is here.
        if call_count - 1 == side_index:
            local, attention = output
            captured_output = (
                local.detach().cpu().clone(),
                attention.detach().cpu().clone(),
            )

    def attention_post_hook(_module, args, output):
        nonlocal attention_call_count, attention_patch_count
        current_index = attention_call_count
        attention_call_count += 1
        if current_index != side_index or "attention_weights" not in components:
            return None
        if len(args) < 3:
            raise RuntimeError("Unexpected scaled-attention inputs")
        value = args[2]
        patched = aligned_attention.to(device=value.device, dtype=value.dtype).unsqueeze(1)
        if (
            patched.shape[0] != value.shape[0]
            or patched.shape[1] != 1
            or patched.shape[2] != value.shape[1]
        ):
            raise RuntimeError(
                f"Aligned attention shape {tuple(patched.shape)} is incompatible with "
                f"value shape {tuple(value.shape)}"
            )
        attention_patch_count += 1
        return torch.bmm(patched, value), patched

    attention_module = model.attn_model_list[frozen_model.num_layers - 1]
    path_handles = []
    path_counts = {name: 0 for name in components & {
        "projected_query", "candidate_key", "candidate_value",
        "attention_residual", "merger_root_state",
    }}
    projected_value_output = None

    def donor_query(reference):
        src = donor.src.to(device=reference.device, dtype=reference.dtype).unsqueeze(1)
        src_t = donor.src_t.to(device=reference.device, dtype=reference.dtype)
        return torch.cat([src, torch.zeros_like(src), src_t], dim=2)

    def projection_hook(component):
        def hook(_module, args):
            if call_count - 1 != side_index:
                return None
            path_counts[component] += 1
            if component == "projected_query":
                return (donor_query(args[0]),)
            token = torch.cat([
                donor.seq[:, donor_slot, :], donor.seq_e[:, donor_slot, :],
                donor.seq_t[:, donor_slot, :],
            ], dim=-1).to(device=args[0].device, dtype=args[0].dtype)
            value = args[0].clone()
            value[:, recipient_slot, :] = token
            return (value,)
        return hook

    def capture_projected_value(_module, _args, output):
        nonlocal projected_value_output
        if call_count - 1 == side_index:
            projected_value_output = output

    def residual_hook(_module, args):
        if call_count - 1 != side_index:
            return None
        if projected_value_output is None:
            raise RuntimeError("Attention output projection was not captured")
        path_counts["attention_residual"] += 1
        # Eval dropout is identity. Reconstruct the addition exactly, rather
        # than subtracting an already-rounded recipient residual from its sum.
        return (projected_value_output + donor_query(args[0]),)

    def merger_hook(_module, args):
        if call_count - 1 != side_index:
            return None
        path_counts["merger_root_state"] += 1
        return args[0], donor.src.to(device=args[1].device, dtype=args[1].dtype)

    for component, projection_name in (
        ("projected_query", "w_qs"),
        ("candidate_key", "w_ks"),
        ("candidate_value", "w_vs"),
    ):
        if component in components:
            projection = getattr(attention_module.multi_head_target, projection_name)
            path_handles.append(projection.register_forward_pre_hook(projection_hook(component)))
    if "attention_residual" in components:
        path_handles.append(attention_module.multi_head_target.fc.register_forward_hook(
            capture_projected_value
        ))
        path_handles.append(attention_module.multi_head_target.layer_norm.register_forward_pre_hook(
            residual_hook
        ))
    if "merger_root_state" in components:
        path_handles.append(attention_module.merger.register_forward_pre_hook(merger_hook))
    pre_handle = attention_module.register_forward_pre_hook(pre_hook)
    post_handle = attention_module.register_forward_hook(post_hook)
    attention_handle = None
    if "attention_weights" in components:
        scaled_attention = attention_module.multi_head_target.attention
        attention_handle = scaled_attention.register_forward_hook(attention_post_hook)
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
        if attention_handle is not None:
            attention_handle.remove()
        for handle in path_handles:
            handle.remove()

    if call_count != 2:
        raise RuntimeError(f"Expected exactly two top-layer attention calls; got {call_count}")
    if captured_inputs is None or captured_output is None:
        raise RuntimeError(f"Failed to capture the {side} root attention call")
    expected_patch_count = int(bool(components))
    if patch_count != expected_patch_count:
        raise RuntimeError(
            f"Expected {expected_patch_count} patch applications; got {patch_count}"
        )
    if "attention_weights" in components and attention_call_count != 2:
        raise RuntimeError(
            f"Expected exactly two top-layer scaled-attention calls; got {attention_call_count}"
        )
    expected_attention_patch_count = int("attention_weights" in components)
    if attention_patch_count != expected_attention_patch_count:
        raise RuntimeError(
            f"Expected {expected_attention_patch_count} attention patches; "
            f"got {attention_patch_count}"
        )
    if any(count != 1 for count in path_counts.values()):
        raise RuntimeError(f"Expected exactly one patch per selected path: {path_counts}")
    src, src_t, seq, seq_t, seq_e, mask = captured_inputs
    local, attention = captured_output
    state = RootAttentionState(
        side=side,
        event_ids=root_events,
        neighbor_nodes=root_nodes,
        event_times=root_times,
        src=src,
        src_t=src_t,
        seq=seq,
        seq_t=seq_t,
        seq_e=seq_e,
        mask=mask,
        local=local,
        attention=attention,
    )
    return RootAttentionRun(
        logit=float(value[0].detach().cpu().item()),
        state=state,
        top_layer_call_count=call_count,
        patch_count=patch_count,
    )
