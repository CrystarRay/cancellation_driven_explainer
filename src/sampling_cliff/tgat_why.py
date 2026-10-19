"""TGAT-only exploratory factorial analysis and computational-path diagnostics."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import tarfile
import time

import numpy as np
import torch

from .component_patching import PATCHES, run_case
from .data import load_config, load_dataset, resolve_path
from .model import FrozenTGAT, sha256_file
from .summarize import distribution_record


PATHS = {
    "candidate_key": frozenset({"candidate_key"}),
    "candidate_value": frozenset({"candidate_value"}),
    "candidate_key_value": frozenset({"candidate_key", "candidate_value"}),
    "projected_query": frozenset({"projected_query"}),
    "attention_residual": frozenset({"attention_residual"}),
    "merger_root_state": frozenset({"merger_root_state"}),
    "root_bypasses": frozenset({"attention_residual", "merger_root_state"}),
    "all_root_paths": frozenset({"projected_query", "attention_residual", "merger_root_state"}),
    "all_five_paths": frozenset({"candidate_key", "candidate_value", "projected_query",
                                 "attention_residual", "merger_root_state"}),
    **{name: PATCHES[name] for name in (
        "content_and_time", "root_query", "candidate_content_time_and_root_query"
    )},
}
RECONSTRUCTIONS = {
    "candidate_key_value": "content_and_time",
    "all_root_paths": "root_query",
    "all_five_paths": "candidate_content_time_and_root_query",
}


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _vector(values, keys):
    if set(values) != set(keys):
        raise ValueError("Factorial profiles do not have identical coordinates")
    vector = np.asarray([values[key] for key in keys], dtype=np.float64)
    if not np.isfinite(vector).all():
        raise ValueError("Non-finite factorial profile")
    return vector


def factorial_terms(outside, e11, e01, e10, e00):
    """Raw vector decomposition, with main effects referenced to the E00 corner."""
    terms = {
        "candidate": e01 - e00,
        "root_state": e10 - e00,
        "interaction": e11 - e10 - e01 + e00,
        "residual": e00 - outside,
    }
    error = float(np.max(np.abs(sum(terms.values()) - (e11 - outside)), initial=0.0))
    if error > 1e-10:
        raise RuntimeError(f"Raw factorial reconstruction error: {error}")
    return terms, error


def factorial_analysis(source, seed):
    rows = []
    for case in source["cases"]:
        keys = sorted(case["inside_effects"], key=int)
        inside = _vector(case["inside_effects"], keys)
        outside = _vector(case["outside_effects"], keys)
        e01 = _vector(case["patches"]["root_query"]["effects"], keys)
        e10 = _vector(case["patches"]["content_and_time"]["effects"], keys)
        e00 = _vector(case["patches"]["candidate_content_time_and_root_query"]["effects"], keys)
        terms, error = factorial_terms(outside, inside, e01, e10, e00)
        delta = inside - outside
        norm_squared = float(np.dot(delta, delta))
        rows.append({
            "target_event_id": case["target_event_id"], "reconstruction_error": error,
            "natural_change_l1": float(np.abs(delta).sum()),
            "terms": {name: {
                "l1": float(np.abs(value).sum()),
                "signed_projection_on_natural_change": (
                    float(np.dot(value, delta) / norm_squared) if norm_squared > 1e-20 else None
                ),
                "event_effects": dict(zip(keys, value.tolist())),
            } for name, value in terms.items()},
        })
    summary = {}
    for name in ("candidate", "root_state", "interaction", "residual"):
        projections = [row["terms"][name]["signed_projection_on_natural_change"] for row in rows]
        projections = [value for value in projections if value is not None]
        summary[name] = {
            "l1": distribution_record([row["terms"][name]["l1"] for row in rows], seed),
            "signed_projection": distribution_record(projections, seed),
            "positive_projection_count": sum(value > 0 for value in projections),
            "negative_projection_count": sum(value < 0 for value in projections),
        }
    return {"case_count": len(rows), "reference": "main effects at donor-root/donor-candidate E00",
            "status": "posthoc_reanalysis_of_previously_observed_profiles",
            "summary": summary, "cases": rows,
            "maximum_reconstruction_error": max(row["reconstruction_error"] for row in rows)}


def _summarize(cases, seed):
    summary = {}
    for name in PATHS:
        reductions, raw_reductions = [], []
        for case in cases:
            patch = case["patches"][name]
            reductions.append(patch["dependency_distance_absolute_reduction"])
            keys = list(case["outside_effects"])
            outside = _vector(case["outside_effects"], keys)
            inside = _vector(case["inside_effects"], keys)
            hybrid = _vector(patch["effects"], keys)
            raw_reductions.append(float(np.abs(inside - outside).sum() - np.abs(hybrid - outside).sum()))
        summary[name] = {
            "nl1_distance_reduction": distribution_record(reductions, seed),
            "positive_nl1_reduction_count": sum(value > 0 for value in reductions),
            "raw_l1_distance_reduction": distribution_record(raw_reductions, seed),
            "positive_raw_reduction_count": sum(value > 0 for value in raw_reductions),
        }
    return summary


def run(config_path, input_path, output_path, count):
    root = Path(__file__).resolve().parents[2]
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = json.loads(Path(input_path).read_text())
    base_path = Path(input_path).parent / f"{config['dataset']}_batch100.json"
    base = json.loads(base_path.read_text())
    base_cases = {case["probe"]["target"]["event_id"]: case for case in base["cases"]}
    data = load_dataset(config, root)
    frozen = FrozenTGAT(data, config, root)
    protocol = root / "explore_outputs/tgnn_mechanism_discovery/PREREG_TGAT_WHY_PATHS.md"
    files = [*sorted((root / "src/sampling_cliff").glob("*.py")),
             *sorted((root / "vendor").rglob("*.py")),
             *sorted((root / "tests").glob("*.py")),
             Path(config_path).resolve(), Path(input_path).resolve(), base_path.resolve(), protocol]
    provenance = {str(path.resolve()): sha256_file(path) for path in files}
    archive_path = Path(str(output_path) + ".sources.tar.gz")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in files:
            if path.suffix != ".json":
                archive.add(path, arcname=str(path.resolve()).lstrip("/"))
    started = time.monotonic()
    cases = []
    for old_case in source["cases"][:count]:
        case = run_case(frozen, base_cases[old_case["target_event_id"]], patches=PATHS)
        if case["panel_event_ids"] != old_case["panel_event_ids"]:
            raise RuntimeError("Readout differs from the frozen joint-path panel")
        reconstruction = {}
        for split, original in RECONSTRUCTIONS.items():
            a, b = case["patches"][split], case["patches"][original]
            reconstruction[split] = max(
                abs(a["patched_inside_logit"] - b["patched_inside_logit"]),
                *(abs(a["effects"][key] - b["effects"][key]) for key in a["effects"]),
            )
        if max(reconstruction.values()) > 1e-6:
            raise RuntimeError(f"Path reconstruction identity failed: {reconstruction}")
        case["path_reconstruction_errors"] = reconstruction
        case["old_profile_maximum_drift"] = max(
            abs(case[condition][key] - old_case[condition][key])
            for condition in ("outside_effects", "inside_effects") for key in case[condition]
        )
        if case["old_profile_maximum_drift"] > 1e-5:
            raise RuntimeError("Recomputed original profiles differ from the saved setting")
        cases.append(case)
        _save(str(output_path) + ".progress.json", {"completed": len(cases), "requested": count,
                                                    "cases": cases})
        print(f"{config['dataset']} completed {len(cases)}/{count}", flush=True)
    result = {
        "status": "exploratory_tgat_computational_path_followup", "dataset": config["dataset"],
        "created_at": datetime.now(timezone.utc).isoformat(), "case_count": len(cases),
        "selection": "unchanged frozen hash-order prefix; previously examined targets",
        "effect_sign": "baseline-minus-fixed-window-masked-logit",
        "interpretation": "sufficient hybrid restoration paths, not unique natural mediation",
        "summary": _summarize(cases, seed), "cases": cases,
        "factorial": factorial_analysis({"cases": cases}, seed),
        "file_sha256": provenance, "source_archive_sha256": sha256_file(archive_path),
        "checkpoint_sha256": frozen.checkpoint_sha256,
        "asset_sha256": {name: sha256_file(resolve_path(config["paths"][name], root))
                         for name in ("events", "node_features", "edge_features")},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "runtime": {"elapsed_seconds": time.monotonic() - started,
                    "python": platform.python_version(), "torch": torch.__version__,
                    "torch_threads": torch.get_num_threads(), "seed": seed},
    }
    _save(output_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--reanalyze-existing", action="store_true")
    args = parser.parse_args()
    if args.reanalyze_existing:
        source = json.loads(Path(args.input).read_text())
        result = factorial_analysis(source, int(load_config(args.config)["seed"]))
        result["input_sha256"] = sha256_file(args.input)
        _save(args.output, result)
    else:
        result = run(args.config, args.input, args.output, args.count)
    print(json.dumps({"output": args.output, "case_count": result["case_count"]}))


if __name__ == "__main__":
    main()
