from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .schemas import SampleOccurrence, TargetEvent


def trace_receptive_field(
    finder,
    target: TargetEvent,
    *,
    num_layers: int,
    num_neighbors: int,
    recurse_source: bool = True,
) -> list[SampleOccurrence]:
    occurrences: list[SampleOccurrence] = []

    def visit(
        root_side: str,
        node: int,
        cutoff: float,
        remaining_layers: int,
        path: tuple[int, ...],
        depth: int,
    ) -> None:
        if remaining_layers == 0:
            return
        nodes, events, times = finder.get_temporal_neighbor(
            np.asarray([node]), np.asarray([cutoff]), num_neighbors=num_neighbors
        )
        # TGAT's recursive source branch samples the same context at every
        # remaining depth. Record it, then follow each event-created branch.
        # TGN graph attention uses the source's fixed input features here;
        # TGAT recursively recomputes the source's lower-layer representation.
        if remaining_layers > 1 and recurse_source:
            visit(root_side, node, cutoff, remaining_layers - 1, path, depth + 1)
        for slot, (neighbor, event_id, event_time) in enumerate(
            zip(nodes[0], events[0], times[0])
        ):
            if int(neighbor) == 0:
                continue
            event_path = path + (int(event_id),)
            occurrences.append(
                SampleOccurrence(
                    root_side=root_side,
                    depth=depth,
                    path=event_path,
                    query_node=int(node),
                    cutoff=float(cutoff),
                    slot=int(slot),
                    neighbor_node=int(neighbor),
                    event_id=int(event_id),
                    event_time=float(event_time),
                )
            )
            if remaining_layers > 1:
                visit(
                    root_side,
                    int(neighbor),
                    float(event_time),
                    remaining_layers - 1,
                    event_path,
                    depth + 1,
                )

    visit("source", target.source, target.timestamp, num_layers, (), 1)
    visit("destination", target.destination, target.timestamp, num_layers, (), 1)
    return occurrences


def unique_event_ids(occurrences: Iterable[SampleOccurrence]) -> set[int]:
    return {row.event_id for row in occurrences}


def occurrence_keys(occurrences: Iterable[SampleOccurrence]) -> set[tuple]:
    return {
        (row.root_side, row.depth, row.path, row.query_node, row.slot, row.event_id)
        for row in occurrences
    }


def full_occurrence_signature(occurrences: Iterable[SampleOccurrence]) -> tuple[tuple, ...]:
    return tuple(
        (
            row.root_side,
            row.depth,
            row.path,
            row.query_node,
            row.cutoff,
            row.slot,
            row.neighbor_node,
            row.event_id,
            row.event_time,
        )
        for row in occurrences
    )
