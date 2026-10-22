"""Native model host shared by every explainer.

All methods use the same native QIEA-TGX model code, checkpoints, data,
neighbor finder, candidate construction and target handling. Only the search
functions differ by method. Nothing in the native sources is modified.
"""
import contextlib
import hashlib
import importlib.util
import io
import sys
import types
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from . import paths

_BOOTSTRAPPED = False


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bootstrap():
    """Put the native tree on sys.path and map the legacy package name."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(paths.NATIVE), str(paths.NATIVE / "Xmethods/codes")]
    import tgnnexplainer
    import TGNNmodels
    import TGNNmodels.xgraph
    tgnnexplainer.ROOT_DIR = TGNNmodels.ROOT_DIR
    tgnnexplainer.xgraph = TGNNmodels.xgraph
    sys.modules["tgnnexplainer.xgraph"] = TGNNmodels.xgraph
    for name in ("tgnnexplainer.xgraph.models.ext.tgn.modules", "TGNNmodels.xgraph.models.ext.tgn.modules"):
        package = types.ModuleType(name)
        package.__path__ = [str(paths.TGN_DEPS)]
        sys.modules[name] = package
    assert Path(TGNNmodels.__file__).resolve().is_relative_to(paths.NATIVE.resolve())
    _BOOTSTRAPPED = True


def compose_config(dataset, backbone, explainer="pg_explainer_tg", scratch=None, config_root=None, device="cpu"):
    """Replicate the hydra composition + pipeline post-processing of the runners."""
    bootstrap()
    from TGNNmodels import ROOT_DIR
    root = Path(config_root or paths.PLUS / "Xmethods/config")
    cfg = OmegaConf.load(root / "config.yaml")
    del cfg.defaults
    cfg.models = OmegaConf.load(root / f"models/{backbone}.yaml")
    cfg.datasets = OmegaConf.load(root / f"datasets/{dataset}.yaml")
    cfg.explainers = OmegaConf.load(root / f"explainers/{explainer}.yaml")
    cfg.models.param = cfg.models.param[dataset]
    cfg.models.ckpt_path = str(ROOT_DIR / "xgraph/models/checkpoints" / f"{backbone}_{dataset}_best.pth")
    cfg.explainers.param = cfg.explainers.param[dataset]
    scratch = Path(scratch) if scratch else Path.cwd() / "scratch"
    cfg.explainers.results_dir = str(scratch / "results")
    cfg.explainers.mcts_saved_dir = str(scratch / "mcts")
    cfg.explainers.explainer_ckpt_dir = str(ROOT_DIR / "xgraph/explainer_ckpts")
    cfg.explainers.use_gpu = device != "cpu"   # native runners pick cuda:device_id when True
    cfg.device_id = 0
    (scratch / "results").mkdir(parents=True, exist_ok=True)
    (scratch / "mcts").mkdir(parents=True, exist_ok=True)
    return cfg


def load_model(dataset, backbone, device="cpu"):
    """Construct the native model exactly as the runners do and load weights."""
    bootstrap()
    from dataset.tg_dataset import load_tg_dataset
    from dataset.utils_dataset import construct_tgat_neighbor_finder
    from TGNNmodels.xgraph.models.ext.tgat.module import TGAN
    from TGNNmodels.xgraph.models.ext.tgn.model.tgn import TGN
    from TGNNmodels.xgraph.models.ext.tgn.utils.data_processing import compute_time_statistics
    cfg = compose_config(dataset, backbone)
    p = cfg.models.param
    with contextlib.redirect_stdout(io.StringIO()):
        events, edge_feats, node_feats = load_tg_dataset(dataset)
    finder = construct_tgat_neighbor_finder(events)
    device = torch.device(device)
    if backbone == "tgat":
        model = TGAN(finder, node_feats, edge_feats, device=device, attn_mode=p.attn_mode,
                     use_time=p.use_time, agg_method=p.agg_method, num_layers=p.num_layers,
                     n_head=p.num_heads, num_neighbors=p.num_neighbors, drop_out=p.dropout)
    else:
        ms, ss, md, sd = compute_time_statistics(events.u.values, events.i.values, events.ts.values)
        model = TGN(finder, node_feats, edge_feats, device=device, n_layers=p.num_layers,
                    n_heads=p.num_heads, dropout=p.dropout, use_memory=True,
                    forbidden_memory_update=True, memory_update_at_start=False,
                    message_dimension=p.message_dimension, memory_dimension=p.memory_dimension,
                    embedding_module_type="graph_attention", message_function="identity",
                    mean_time_shift_src=ms, std_time_shift_src=ss, mean_time_shift_dst=md,
                    std_time_shift_dst=sd, n_neighbors=p.num_neighbors, aggregator_type="last",
                    memory_updater_type="gru", use_destination_embedding_in_message=False,
                    use_source_embedding_in_message=False, dyrep=False)
    state = torch.load(cfg.models.ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return cfg, events, model


_CACHE = {}


def get_model(dataset, backbone, device="cpu"):
    """Process-level cache holding one loaded setting at a time (memory bound)."""
    key = (dataset, backbone, device)
    if key not in _CACHE:
        _CACHE.clear()
        import gc
        gc.collect()
        _CACHE[key] = load_model(dataset, backbone, device)
    return _CACHE[key]


def make_explainer(model, cfg, events, variant="for_pg", device="cpu"):
    """Native PGExplainerExt used for candidate construction (as in the runners)."""
    bootstrap()
    if variant == "for_pg":
        from Xmethods.codes.tgnnexplainer.method.other_baselines_tg_for_pg import PGExplainerExt
    else:
        from Xmethods.codes.tgnnexplainer.method.other_baselines_tg import PGExplainerExt
    e = cfg.explainers
    with contextlib.redirect_stdout(io.StringIO()):
        return PGExplainerExt(model, cfg.models.model_name, e.explainer_name, cfg.datasets.dataset_name,
                              events, e.param.explanation_level, device=torch.device(device),
                              results_dir=e.results_dir, train_epochs=e.param.train_epochs,
                              explainer_ckpt_dir=e.explainer_ckpt_dir, reg_coefs=e.param.reg_coefs,
                              batch_size=e.param.batch_size, lr=e.param.lr, debug_mode=e.debug_mode)


def target_events(events, target, existed):
    """Native target handling: a non-existing target overwrites row idx-1."""
    out = events.copy()
    src, dst, t, idx = int(target[0]), int(target[1]), float(target[2]), int(target[3])
    if existed:
        row = out.iloc[idx - 1]
        assert (int(row.iloc[0]), int(row.iloc[1]), float(row.iloc[2])) == (src, dst, t)
    else:
        out.iloc[idx - 1, 0] = src
        out.iloc[idx - 1, 1] = dst
        out.iloc[idx - 1, 2] = t
    return out


def inputs(target):
    return (np.array([int(target[0])]), np.array([int(target[1])]), np.array([float(target[2])]))


def candidates_for(model, cfg, events, base_explainer, target, existed):
    """Candidate events exactly as each native runner obtains them."""
    ev = target_events(events, target, existed)
    explainer = base_explainer if existed else make_explainer(model, cfg, ev, variant="other")
    with contextlib.redirect_stdout(io.StringIO()):
        explainer._initialize(int(target[3]))
    return ev, list(map(int, explainer.candidate_events))


def native_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
