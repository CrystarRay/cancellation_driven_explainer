"""Synthetic infrastructure check. Random weights; never a benchmark result."""
import json
from pathlib import Path
import random
import tempfile

from host import ROOT, load_host, verify_host


def build_fixture():
    import numpy as np
    import pandas as pd
    import torch
    native, config = load_host()
    torch.set_num_threads(1)
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    config.model.num_neighbors = 2
    config.model.num_layers = 2
    config.model.node_dim = 4
    config.model.time_feat_dim = 4
    from DyGLib.models.TGAT import TGAT
    from DyGLib.models.modules import TGNN, NeuralNetworkSrcDst
    from DyGLib.utils.DataLoader import Data
    from DyGLib.utils.utils import get_neighbor_sampler
    # Native default-value computation samples 10,000 directed rows. Mostly
    # disjoint edges avoid a large join; the last ten form the test neighborhood.
    count = 6000
    src = np.arange(count + 1, dtype=np.int64) * 2 + 1
    dst = src + 1
    src[0] = dst[0] = 0
    src[-10:] = [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]
    dst[-10:] = [3, 4, 5, 2, 5, 4, 4, 3, 2, 5]
    times = np.arange(count + 1, dtype=float)
    ids = np.arange(count + 1)
    labels = np.ones(count + 1)
    types = np.full(count + 1, "0", dtype=object)
    frame = pd.DataFrame(dict(u=src, i=dst, ts=times, idx=ids, label=labels, type=types))
    data = Data(src, dst, times, ids, labels, types, frame)
    features = np.random.normal(size=(count + 1, 2)).astype("float32")
    features[0] = 0
    sampler = get_neighbor_sampler(data, features, sample_neighbor_strategy="recent", seed=1)
    backbone = TGAT(num_nodes=count * 2 + 4, node_dim=4, edge_dim=2,
                    time_feat_dim=4, num_layers=2, num_heads=2, dropout=0, device="cpu")
    model = TGNN(backbone, NeuralNetworkSrcDst(4, num_layers=2, hidden_dim=4)).eval()
    return native, config, model, sampler, data, features


def main():
    import numpy as np
    native, config, model, sampler, data, features = build_fixture()
    explainer = native.make_explainer("shapley_event", model, sampler, sampler, data, data, None, features)
    explainer.initialize()
    result = explainer.explain_instance(1, 2, 6001.0, silent=True)
    coalitions, sg_src, sg_dst = explainer.build_coalitions(result)
    assert coalitions.shape[0] > 2, "Smoke must use a nontrivial native computational subgraph"
    with tempfile.TemporaryDirectory() as tmp:
        filename = "1_to_2_6001.0.npz"
        native.write_explanation(str(Path(tmp) / filename), coalitions, sg_src, sg_dst)
        evaluation = native.evaluate_file(filename, tmp, model, sampler, data)
        assert len(evaluation) == len(native.SPARSITY_THRESHOLDS)
        assert np.isfinite(evaluation["fidelity_plus_logit"]).all()
        assert abs(evaluation.iloc[0]["fidelity_plus_logit"]) < 1e-6
        assert abs(evaluation.iloc[-1]["fidelity_minus_logit"]) < 1e-6
        # Independent arithmetic check against upstream predictions, not a
        # second evaluator used to generate reported results.
        np.testing.assert_allclose(evaluation.fidelity_plus_logit,
                                   abs(evaluation.logits_neg - evaluation.logit_complete))
        # Same saved explanation evaluated twice must agree.
        again = native.evaluate_file(filename, tmp, model, sampler, data)
        np.testing.assert_allclose(evaluation.fidelity_plus_logit, again.fidelity_plus_logit)
    report = {"status": "PASS", "kind": "synthetic_random_weight_infrastructure_only",
              "host": verify_host(), "native_explainer": type(explainer).__name__,
              "events": len(result[0]), "native_grid_points": len(evaluation),
              "checks": ["official SHAP initialize/explain/build", "native serialization/evaluation",
                         "empty-removal identity", "full-retention identity", "replay agreement"],
              "benchmark_result": False}
    output = ROOT / "runs/native_framework_smoke"
    output.mkdir(parents=True, exist_ok=True)
    (output / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
