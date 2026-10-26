"""Benchmark glue for the standalone CancellationExplainer (bench/standalone): loads the explained model through the
shared benchmark host and supplies the native forward. Not part of the explainer itself."""
import contextlib
import io

import torch

from . import host
from .standalone import DEFAULTS, CancellationExplainer


class StandaloneRunner:
    def __init__(self, variant, dataset, backbone, kind, phi, **params):
        p = dict(DEFAULTS, **params)
        if torch.cuda.is_available():
            # hard per-process cap (Windows otherwise spills VRAM allocations into system RAM)
            torch.cuda.set_per_process_memory_fraction(float(p["gpu_mem_fraction"]))
        native_device = p["native_device"] if torch.cuda.is_available() else "cpu"
        self.cfg, self.events, self.model = host.get_model(dataset, backbone, native_device)
        self.explainer = CancellationExplainer(self.model, backbone, kind, phi, name=variant, **params)

    def run_case(self, case):
        model = self.model

        def forward(kept):
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
                v = model.get_prob(*host.inputs(case["target"]), edge_idx_preserve_list=kept, logit=True)
            return float(v.detach().cpu().view(-1)[0])
        return self.explainer.explain(case, forward)
