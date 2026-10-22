"""Official CoDy search (temporal policy, max_steps=200) on the native QIEA
models, ported from explore_outputs/tgnn_sota_comparison/qiea_native/cody_bridge.py.

The official tree search and selection policy are unchanged. The connector
supplies the frozen plan candidates and stops expansion at the floor cap.
CoDy's counterfactual criterion is logit-sign based, so it applies to both
existing (positive logit) and non-existing (negative logit) CF targets.
"""
import sys
import types
from types import SimpleNamespace

import numpy as np

from . import host, paths

_LOADED = False


def _load():
    global _LOADED, COL_ID, CoDy, TGNNWrapper, TemporalSelectionPolicy
    if not _LOADED:
        # CoDy imports IPython only to detect notebooks for its progress bar.
        # IPython's sqlite3 DLL is blocked by this host's Application Control
        # policy; get_ipython() -> None reproduces the terminal (non-notebook) path.
        if "IPython" not in sys.modules:
            stub = types.ModuleType("IPython")
            stub.get_ipython = lambda: None
            sys.modules["IPython"] = stub
        sys.path.insert(0, str(paths.CODY))
        from cody.constants import COL_ID
        from cody.explainer.cody import CoDy
        from cody.implementations.connector import TGNNWrapper
        from cody.selection import TemporalSelectionPolicy
        _LOADED = True


def explain(model, events, case, kind, phi):
    _load()
    factual, existed = paths.TYPES[kind]
    assert not factual, "CoDy is a counterfactual explainer"
    cap = case["floor_caps"][str(float(phi))]
    target = case["target"]
    ev = host.target_events(events, target, existed)

    class Wrapper(TGNNWrapper):
        def __init__(self):
            frame = ev.rename(columns={"u": "user_id", "i": "item_id", "ts": "timestamp", "label": "state_label"})
            super().__init__(model, SimpleNamespace(directed=False, events=frame), 2, "QIEA-native", use_memory=False)
            self.evaluations = []

        def initialize(self, *a, **k):
            pass

        def reset_model(self):
            self.model.eval()

        def predict(self, event_id, result_as_logit=False):
            assert event_id == int(target[3])
            return self.model.get_prob(*host.inputs(target), logit=result_as_logit), None

        def compute_edge_probabilities_for_subgraph(self, event_id, edges_to_drop, result_as_logit=False,
                                                    event_ids_to_rollout=None):
            assert event_id == int(target[3])
            deleted = set(map(int, edges_to_drop))
            cands = set(case["candidates"])
            assert deleted.issubset(cands) and len(deleted) <= cap
            value = self.model.get_prob(*host.inputs(target), edge_idx_preserve_list=sorted(cands - deleted),
                                        logit=result_as_logit)
            self.evaluations.append(sorted(deleted))
            return value, None

    class Provider:
        def __init__(self, wrapper):
            self.wrapper = wrapper

        def get_fixed_size_k_hop_temporal_subgraph(self, num_hops, base_event_id, size):
            frame = self.wrapper.dataset.events
            return frame[frame[COL_ID].isin(case["candidates"])].copy()

    class Capped(TemporalSelectionPolicy):
        def rank_subgraph(self, base_event_id, excluded_events, known_cf_examples=None):
            if len(set(map(int, excluded_events))) >= cap:
                return np.asarray([], dtype=np.int64)
            return super().rank_subgraph(base_event_id, excluded_events, known_cf_examples)

    class Bounded(CoDy):
        def __init__(self, wrapper):
            super().__init__(wrapper, candidates_size=len(case["candidates"]), selection_policy="temporal",
                             max_steps=200, approximate_predictions=False)
            self.subgraph_generator = Provider(wrapper)

        def _create_sampler(self, subgraph, explained_event_id, original_prediction):
            return Capped(subgraph)

    wrapper = Wrapper()
    result = Bounded(wrapper).explain(int(target[3]))
    deleted = sorted(map(int, result.event_ids))
    assert len(deleted) <= cap
    p0 = float(model.get_prob(*host.inputs(target))[0])
    return deleted, len(case["candidates"]), p0
