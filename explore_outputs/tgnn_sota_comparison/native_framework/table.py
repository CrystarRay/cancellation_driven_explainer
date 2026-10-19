"""Render complete, comparable five-seed runs only; never pool native hosts."""
import argparse
import json
from pathlib import Path
import statistics

from host import sha256

NAMES = {"temgx": "TemGX", "tempme": "TempME", "tgnn": "T-GNNExplainer",
         "cody": "CoDy", "shapley_event": "TGNNSHAP", "ours": "Ours", "qiea": "QIEA-TGX"}
COMPATIBILITY = ("host", "dataset_config", "model_config", "checkpoint_sha256",
                 "data_sha256", "targets_sha256", "metric", "threshold_index",
                 "default_event_evaluation", "shap_api_bridge_sha256")


def render(paths):
    rows = {}
    signatures = {}
    predictions = {}
    method_versions = {}
    for path in paths:
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest.get("checkpoint_stage") == "provisional":
            raise ValueError(f"Provisional checkpoint cannot enter the final table: {path}")
        if manifest["status"] != "complete":
            raise ValueError(f"Incomplete run: {path}")
        if manifest["ledger_sha256"] != sha256(path / "ledger.jsonl"):
            raise ValueError(f"Ledger changed after run: {path}")
        records = [json.loads(line) for line in (path / "ledger.jsonl").read_text().splitlines()]
        if len(records) != manifest["target_count"] or any(r["status"] != "ok" for r in records):
            raise ValueError(f"Missing/failed targets: {path}")
        keys = [(r["src"], r["dst"], r["timestamp"]) for r in records]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Repeated targets: {path}")
        key = (manifest["dataset"], manifest["model"])
        signature = json.dumps({k: manifest[k] for k in COMPATIBILITY}, sort_keys=True)
        signature += json.dumps(sorted(keys))
        if key in signatures and signature != signatures[key]:
            raise ValueError(f"Incomparable protocols/checkpoints/targets in row {key}")
        signatures[key] = signature
        for r in records:
            target = (key, r["src"], r["dst"], r["timestamp"])
            if target in predictions and abs(predictions[target] - r["original_logit"]) > 1e-5:
                raise ValueError(f"Original predictions differ across methods/seeds: {target}")
            predictions[target] = r["original_logit"]
        method_key = (key, manifest["method"])
        version = (manifest["plugin_sha256"], manifest["explainer_config"], manifest["explainer_assets"])
        if method_key in method_versions and method_versions[method_key] != version:
            raise ValueError(f"Method implementation differs between seeds: {method_key}")
        method_versions[method_key] = version
        method_runs = rows.setdefault(key, {}).setdefault(manifest["method"], {})
        seed = manifest["seed"]
        if seed in method_runs:
            raise ValueError(f"Duplicate seed {seed} for {key}/{manifest['method']}")
        values = [r["fidelity"] for r in records]
        import math
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Nonfinite fidelity")
        method_runs[seed] = statistics.mean(values)
    methods = [m for m in NAMES if m != "qiea" or any(m in r for r in rows.values())]
    lines = ["| Dataset | Model | " + " | ".join(NAMES[m] for m in methods) + " |",
             "|---|---|" + "---|" * len(methods)]
    for (dataset, model), results in sorted(rows.items()):
        cells = []
        for method in methods:
            seeds = results.get(method, {})
            if not seeds:
                cells.append("—")
            elif set(seeds) != set(range(5)):
                raise ValueError(f"{dataset}/{model}/{method} needs seeds 0..4")
            else:
                values = list(seeds.values())
                cells.append(f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}")
        lines.append(f"| {dataset} | {model} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(render(args.runs))
