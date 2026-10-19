"""Isolated bootstrap for the copied QIEA native repository; no search rewrites."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "sources/QIEA-TGX-native"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    def native_number(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(f"Cannot serialize {type(item).__name__}")
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=native_number) + "\n")


def bootstrap():
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(SOURCE), str(SOURCE / "Xmethods/codes")]
    # The distributed TGN files still import the older package name. Resolve
    # that name to THIS copied tree, without importing the other project.
    import tgnnexplainer
    import TGNNmodels
    import TGNNmodels.xgraph
    tgnnexplainer.ROOT_DIR = TGNNmodels.ROOT_DIR
    tgnnexplainer.xgraph = TGNNmodels.xgraph
    sys.modules["tgnnexplainer.xgraph"] = TGNNmodels.xgraph
    for name in ("tgnnexplainer.xgraph.models.ext.tgn.modules", "TGNNmodels.xgraph.models.ext.tgn.modules"):
        package = types.ModuleType(name)
        package.__path__ = [str(HERE / "dependencies/tgn_modules")]
        sys.modules[name] = package
    assert Path(TGNNmodels.__file__).resolve().is_relative_to(SOURCE)


def native_module(filename):
    spec = importlib.util.spec_from_file_location(
        "native_" + filename.replace("-", "_"), SOURCE / "Xmethods/codes" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load(dataset="wikipedia"):
    bootstrap()
    from dataset.tg_dataset import load_tg_dataset
    from dataset.utils_dataset import construct_tgat_neighbor_finder
    from TGNNmodels.xgraph.models.ext.tgat.module import TGAN
    from Xmethods.codes.tgnnexplainer.method.other_baselines_tg_for_pg import PGExplainerExt

    cfg_dir = SOURCE / "Xmethods/config"
    cfg = OmegaConf.load(cfg_dir / "config.yaml")
    del cfg.defaults
    cfg.models = OmegaConf.load(cfg_dir / "models/tgat.yaml")
    cfg.datasets = OmegaConf.load(cfg_dir / f"datasets/{dataset}.yaml")
    cfg.explainers = OmegaConf.load(cfg_dir / "explainers/pg_explainer_tg.yaml")
    cfg.models.param = cfg.models.param[dataset]
    cfg.explainers.param = cfg.explainers.param[dataset]
    cfg.explainers.use_gpu = False
    cfg.factual, cfg.existed = 0, 1
    cfg.device_id = 0
    events, edges, nodes = load_tg_dataset(dataset)
    p = cfg.models.param
    model = TGAN(construct_tgat_neighbor_finder(events), nodes, edges,
                 device=torch.device("cpu"), attn_mode=p.attn_mode,
                 use_time=p.use_time, agg_method=p.agg_method,
                 num_layers=p.num_layers, n_head=p.num_heads,
                 num_neighbors=p.num_neighbors, drop_out=p.dropout)
    checkpoint = SOURCE / f"TGNNmodels/xgraph/models/checkpoints/tgat_{dataset}_best.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    e = cfg.explainers.param
    explainer = PGExplainerExt(
        model, "tgat", "pg_explainer_tg", dataset, events, e.explanation_level,
        device=torch.device("cpu"), results_dir=str(HERE / "unused_results"),
        explainer_ckpt_dir=str(SOURCE / "TGNNmodels/xgraph/explainer_ckpts"),
        train_epochs=e.train_epochs, reg_coefs=e.reg_coefs,
        batch_size=e.batch_size, lr=e.lr, debug_mode=False, verbose=False)
    # QIEA uses only native candidate initialization, not PG training/scoring.
    return cfg, events, model, explainer, checkpoint


def inputs(row):
    return np.array([int(row[0])]), np.array([int(row[1])]), np.array([float(row[2])])


def verify_copy():
    manifest = json.loads((HERE / "COPY_MANIFEST.json").read_text())
    for f in manifest["files"]:
        p = SOURCE / f["path"]
        if p.is_symlink() or sha256(p) != f["sha256"]:
            raise RuntimeError(f"Copied source/asset differs: {p}")
    dependencies = json.loads((HERE / "DEPENDENCY_MANIFEST.json").read_text())
    for f in dependencies["files"]:
        assert sha256(HERE / f["path"]) == f["sha256"], f["path"]
    return len(manifest["files"])
