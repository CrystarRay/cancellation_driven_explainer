"""Official CoDy search on QIEA TGAT, with an explicit candidate/cap adapter.

The official tree search and temporal ranking are unchanged. The connector
supplies the frozen QIEA candidates and stops expansion at the common cap.
This is a port to the QIEA benchmark, not a reproduction of CoDy's native table.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from common import HERE, inputs, load, sha256, verify_copy, write_json

CODY = HERE.parent / "sources/CoDy"
sys.path.insert(0, str(CODY))
from cody.constants import COL_ID
from cody.explainer.cody import CoDy
from cody.implementations.connector import TGNNWrapper
from cody.selection import TemporalSelectionPolicy


class QIEAWrapper(TGNNWrapper):
    def __init__(self, model, events, case):
        frame = events.rename(columns={"u": "user_id", "i": "item_id", "ts": "timestamp", "label": "state_label"})
        dataset = SimpleNamespace(directed=False, events=frame)
        super().__init__(model, dataset, 2, "QIEA-TGAT", use_memory=False)
        self.case = case
        self.evaluations = []

    def initialize(self, *args, **kwargs):
        pass  # TGAT has no recurrent memory.

    def reset_model(self):
        self.model.eval()

    def predict(self, event_id, result_as_logit=False):
        assert event_id == int(self.case["target"][3])
        value = self.model.get_prob(*inputs(self.case["target"]), logit=result_as_logit)
        return value, None

    def compute_edge_probabilities_for_subgraph(self, event_id, edges_to_drop,
                                               result_as_logit=False, event_ids_to_rollout=None):
        assert event_id == int(self.case["target"][3])
        deleted = set(map(int, edges_to_drop))
        candidates = set(self.case["candidates"])
        assert deleted.issubset(candidates)
        assert len(deleted) <= self.case["qiea_budget"]
        value = self.model.get_prob(*inputs(self.case["target"]),
                                    edge_idx_preserve_list=sorted(candidates-deleted), logit=result_as_logit)
        self.evaluations.append({"deleted": sorted(deleted), "logit": float(value[0])})
        return value, None


class CandidateProvider:
    def __init__(self, wrapper):
        self.wrapper = wrapper

    def get_fixed_size_k_hop_temporal_subgraph(self, num_hops, base_event_id, size):
        frame = self.wrapper.dataset.events
        return frame[frame[COL_ID].isin(self.wrapper.case["candidates"])].copy()


class CappedTemporalPolicy(TemporalSelectionPolicy):
    def __init__(self, subgraph, cap):
        super().__init__(subgraph)
        self.cap = cap

    def rank_subgraph(self, base_event_id, excluded_events, known_cf_examples=None):
        if len(set(map(int, excluded_events))) >= self.cap:
            return np.asarray([], dtype=np.int64)
        return super().rank_subgraph(base_event_id, excluded_events, known_cf_examples)


class BoundedCoDy(CoDy):
    def __init__(self, wrapper):
        super().__init__(wrapper, candidates_size=len(wrapper.case["candidates"]),
                         selection_policy="temporal", max_steps=200, approximate_predictions=False)
        self.subgraph_generator = CandidateProvider(wrapper)

    def _create_sampler(self, subgraph, explained_event_id, original_prediction):
        return CappedTemporalPolicy(subgraph, self.tgnn.case["qiea_budget"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan_path, out = Path(args.plan).resolve(), Path(args.output).resolve()
    plan = json.loads(plan_path.read_text())
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    verify_copy()
    _, events, model, _, checkpoint = load()
    assert sha256(checkpoint) == plan["checkpoint_sha256"]
    core = {str(p.relative_to(CODY)): sha256(p) for p in (CODY / "cody").rglob("*.py")}
    manifest = {"status": "RUNNING", "method": "cody_qiea_capped_temporal",
                "plan_sha256": sha256(plan_path), "checkpoint_sha256": sha256(checkpoint),
                "bridge_sha256": sha256(__file__), "official_core_hashes": core,
                "selection_policy": "temporal", "max_steps": 200,
                "adaptation": "QIEA candidate pool, native QIEA masking, external deletion-cap policy",
                "results": []}
    write_json(out / "manifest.json", manifest)
    try:
        with torch.no_grad():
            for case in plan["cases"]:
                started = time.monotonic()
                wrapper = QIEAWrapper(model, events, case)
                result = BoundedCoDy(wrapper).explain(int(case["target"][3]))
                deleted = sorted(map(int, result.event_ids))
                assert len(deleted) <= case["qiea_budget"]
                j = case["row_index"]
                write_json(out / f"selection_{j:02d}.json", {"deleted": deleted,
                           "original_logit": result.original_prediction,
                           "counterfactual_logit": result.counterfactual_prediction})
                full = float(model.get_prob(*inputs(case["target"]))[0])
                replay = float(model.get_prob(*inputs(case["target"]),
                               edge_idx_preserve_list=sorted(set(case["candidates"])-set(deleted)))[0])
                expected = float(torch.sigmoid(torch.tensor(result.counterfactual_prediction)))
                assert abs(full-case["p_full"]) < 1e-6
                assert abs(replay-expected) < 1e-6
                row = {"row_index": j, "event_id": int(case["target"][3]),
                       "candidate_count": len(case["candidates"]), "deleted": deleted,
                       "deletion_count": len(deleted), "native_budget": case["qiea_budget"],
                       "p_full": full, "p_deleted": replay, "fidelity_pp": 100*(full-replay),
                       "flipped": replay < 0.5, "replay_error": abs(replay-expected),
                       "recorded_candidate_model_calls": len(wrapper.evaluations), "seconds": time.monotonic()-started}
                write_json(out / f"evaluations_{j:02d}.json", wrapper.evaluations)
                write_json(out / f"result_{j:02d}.json", row)
                manifest["results"].append(row)
                write_json(out / "manifest.json", manifest)
                print(json.dumps({"method": "cody", "completed": j+1, "total": 10}), flush=True)
        manifest["status"] = "COMPLETE"
        manifest["mean_fidelity_pp"] = float(np.mean([r["fidelity_pp"] for r in manifest["results"]]))
        manifest["mean_deletions"] = float(np.mean([r["deletion_count"] for r in manifest["results"]]))
    except BaseException:
        manifest["status"] = "FAILED"
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
