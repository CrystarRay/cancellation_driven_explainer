"""Structural-only audit of unused boundary-eligible contexts on either endpoint."""
from experiment import DATASETS, HERE, _load, previous_ids, read, save, sha256_file, stamp
from sampling_cliff.data import target_from_id
from sampling_cliff.probes import find_root_boundary_probe
from sampling_cliff.selection import _selection_key


for dataset in DATASETS:
    config, data, frozen = _load(dataset)
    contexts, targets, paths = previous_ids(dataset)
    candidates = {}
    eligible_sides = 0
    for target_id in range(int(.85 * len(data.events)) + 1, len(data.events) + 1):
        if target_id in targets:
            continue
        target = target_from_id(data.events, target_id)
        sides = []
        for side, node in (("source", target.source), ("destination", target.destination)):
            if node in contexts:
                continue
            probe = find_root_boundary_probe(frozen.neighbor_finder, target, 10,
                events=data.events, root_sides=(side,), rejection_counts={})
            if probe is not None:
                key = _selection_key(int(config["seed"]), dataset, target_id, side)
                sides.append((key, probe))
                eligible_sides += 1
        if not sides:
            continue
        key, probe = min(sides, key=lambda r: r[0])
        prior = candidates.get(probe.context_node)
        if prior is None or key < prior[0]:
            candidates[probe.context_node] = (key, probe)
    ordered = sorted(candidates.values(), key=lambda r: r[0])
    save(HERE / f"{dataset}_structural_inventory.json", {
        "created_at": stamp(), "dataset": dataset, "eligible_sides": eligible_sides,
        "available_unused_contexts": len(ordered),
        "method": "exclude-recorded-targets-and-contexts-before-hash-priority-side-choice",
        "probes": [probe.to_dict() for _, probe in ordered],
        "excluded_contexts": sorted(contexts), "excluded_targets": sorted(targets),
        "prior_inputs": {str(p): sha256_file(p) for p in paths}})
    print(dataset, "unused contexts", len(ordered), "eligible sides", eligible_sides, flush=True)
