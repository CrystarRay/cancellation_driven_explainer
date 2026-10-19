"""Auditable orchestration around the author's unchanged explainer/evaluator calls.

Use one process per method/seed. A plugin factory receives the same seven
arguments (excluding name) as the upstream make_explainer factory.
"""
import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import random
import sys
import traceback

from host import HOST, load_host, sha256, verify_host

METHODS = ("shapley_event", "tempme", "tgnn", "qiea", "ours")


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def load_plugin(path):
    spec = importlib.util.spec_from_file_location("candidate_plugin", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_explainer


def run(args):
    import numpy as np
    import torch
    args.output = args.output.resolve()
    args.targets = args.targets.resolve()
    args.checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    args.data_folder = args.data_folder.resolve() if args.data_folder else None
    args.plugin = args.plugin.resolve() if args.plugin else None
    native, config = load_host(args.dataset, args.device, args.checkpoint, args.data_folder)
    if args.preflight:
        files = [Path(config.model.trained_model_path)] + [
            Path(config.data.folder + getattr(config.data, field))
            for field in ("index_file", "edge_feat_file", "node_feat_file")]
        report = {"host": verify_host(), "files": {str(f): f.is_file() for f in files},
                  "method": args.method, "candidate_plugin": str(args.plugin) if args.plugin else None,
                  "note": "Existence check only; trained explainer assets checked by native factories."}
        print(json.dumps(report, indent=2))
        return 0 if all(f.is_file() for f in files) else 2
    if args.method == "ours" and not args.plugin:
        raise ValueError("Ours requires --plugin PATH; the old six-event implementation is not a DyGLib port")
    if not 0 <= args.threshold_index < len(native.SPARSITY_THRESHOLDS):
        raise ValueError("threshold-index outside native grid")
    args.output.mkdir(parents=True, exist_ok=False)
    seed = args.seed
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    checkpoint = Path(config.model.trained_model_path)
    data_paths = [Path(config.data.folder + getattr(config.data, f))
                  for f in ("index_file", "edge_feat_file", "node_feat_file")]
    manifest = {"schema": 1, "host": verify_host(), "dataset_config": args.dataset,
                "dataset": config.data.dataset_name, "model": config.model.model_name,
                "model_config": asdict(config.model), "method": args.method, "seed": seed,
                "checkpoint_sha256": sha256(checkpoint),
                "checkpoint_stage": args.checkpoint_stage,
                "data_sha256": [sha256(f) for f in data_paths],
                "metric": "fidelity_plus_logit", "threshold_index": args.threshold_index,
                "threshold": float(native.SPARSITY_THRESHOLDS[args.threshold_index]),
                "default_event_evaluation": False, "status": "initializing",
                "shap_api_bridge_sha256": sha256(Path(__file__).with_name("shap_compat.py")),
                "plugin_sha256": sha256(args.plugin) if args.plugin else None}
    save_json(args.output / "manifest.json", manifest)
    model, full_data, train_data, _, _, sampler, train_sampler, random_sampler = native.load_model_and_data()
    # Upstream data loading reseeds Python; reset all RNGs before method creation.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.targets.exists():
        locked = json.loads(args.targets.read_text())
        if locked["data_sha256"] != manifest["data_sha256"] or locked["dataset_config"] != args.dataset:
            raise ValueError("Target manifest belongs to different data/config")
        targets = locked["targets"]
    else:
        state = random.getstate()
        random.seed(42)
        selection = native.select_test_edges(full_data, train_data, args.num_samples)
        random.setstate(state)
        targets = [{"src": int(s), "dst": int(d), "timestamp": float(t)}
                   for s, d, t, _ in zip(*selection)]
        args.targets.parent.mkdir(parents=True, exist_ok=True)
        with args.targets.open("x") as stream:
            json.dump({"dataset_config": args.dataset, "data_sha256": manifest["data_sha256"],
                       "selection": "native select_test_edges, random.seed(42)", "targets": targets}, stream, indent=2)
    keys = [(t["src"], t["dst"], t["timestamp"]) for t in targets]
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError("Targets must be nonempty and unique")
    manifest.update(targets_sha256=sha256(args.targets), target_count=len(targets), status="running")
    save_json(args.output / "manifest.json", manifest)
    factory_args = (model, sampler, train_sampler, full_data, train_data, random_sampler,
                    sampler.edge_features.detach().cpu().numpy())
    explainer = (load_plugin(args.plugin)(*factory_args) if args.method == "ours"
                 else native.make_explainer(args.method, *factory_args))
    explainer.initialize()
    manifest["explainer_config"] = {"tempme": asdict(config.tempME),
                                    "tgnn": asdict(config.tgnnExplainerConfig),
                                    "shapley": asdict(config.shapley), "qiea": asdict(config.qiea)}
    weights_dir = HOST / "Saved_models" / config.data.dataset_name / {
        "tempme": "tempme", "tgnn": "tgnnexplainer"}.get(args.method, "__no_weights__")
    manifest["explainer_assets"] = {str(p.relative_to(HOST)): sha256(p)
                                    for p in sorted(weights_dir.rglob("*")) if p.is_file()}
    save_json(args.output / "manifest.json", manifest)
    directory = args.output / "explanations"
    directory.mkdir()
    success = 0
    with (args.output / "ledger.jsonl").open("w") as ledger:
        for target in targets:
            record = dict(target, status="failed")
            try:
                result = explainer.explain_instance(**target, silent=True)
                coalitions, sg_src, sg_dst = explainer.build_coalitions(result)
                coalitions = np.asarray(coalitions)
                if coalitions.ndim != 2 or not np.isfinite(coalitions).all():
                    raise ValueError("Plugin must return finite, rectangular event-ID coalitions")
                if np.any(coalitions < 0) or np.any(coalitions != coalitions.astype(np.int64)):
                    raise ValueError("Coalitions must contain nonnegative integer event IDs")
                filename = f'{target["src"]}_to_{target["dst"]}_{target["timestamp"]}.npz'
                native.write_explanation(str(directory / filename), coalitions, sg_src, sg_dst)
                if getattr(explainer, "last_audit", None) is not None:
                    save_json(args.output / filename.replace(".npz", ".audit.json"), explainer.last_audit)
                frame = native.evaluate_file(filename, str(directory), model, sampler, full_data)
                frame.to_csv(args.output / filename.replace(".npz", ".csv"), index=False)
                value = float(frame.iloc[args.threshold_index][manifest["metric"]])
                if not np.isfinite(value):
                    raise ValueError("Nonfinite fidelity")
                record.update(status="ok", fidelity=value,
                              original_logit=float(frame.iloc[0]["logit_complete"]),
                              explanation_sha256=sha256(directory / filename))
                success += 1
            except Exception as error:
                record.update(error=repr(error), traceback=traceback.format_exc())
            ledger.write(json.dumps(record, allow_nan=False) + "\n")
            ledger.flush()
    manifest.update(status="complete" if success == len(targets) else "incomplete",
                    succeeded=success, failed=len(targets) - success,
                    ledger_sha256=sha256(args.output / "ledger.jsonl"))
    save_json(args.output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0 if success == len(targets) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--dataset", default="Wikipedia")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--checkpoint-stage", choices=("complete", "provisional"), default="complete")
    parser.add_argument("--data-folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--threshold-index", type=int, default=20)
    parser.add_argument("--plugin", type=Path)
    parser.add_argument("--preflight", action="store_true")
    sys.exit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
