"""Check port identities, hook cleanup, and native saved-coalition evaluation."""
import copy
import json
from pathlib import Path
import tempfile

import numpy as np

from host import ROOT, sha256
from smoke import build_fixture


def main():
    native, config, model, sampler, data, features = build_fixture()
    from ours import make_explainer
    explainer = make_explainer(model, sampler, sampler, data, data, None, features)
    explainer.initialize()
    original_weights = {k: v.clone() for k, v in model.state_dict().items()}
    coalitions = explainer.explain_instance(1, 2, 6001.0)
    report = dict(explainer.last_audit)
    n = len(explainer.events)
    assert n > 6
    assert all(np.count_nonzero(row) == i + 1 for i, row in enumerate(coalitions))
    assert len(np.unique(coalitions[-1])) == n
    assert not model.backbone.projectors[0]._forward_hooks
    assert all((original_weights[k] == v).all() for k, v in model.state_dict().items())
    with tempfile.TemporaryDirectory() as tmp:
        filename = "1_to_2_6001.0.npz"
        native.write_explanation(str(Path(tmp) / filename), coalitions, None, None)
        evaluation = native.evaluate_file(filename, tmp, model, sampler, data)
        # Independently delete the selected events with native keep_events and
        # compare logits to the host's complement evaluation at every budget.
        selected_sets = []
        for threshold in native.SPARSITY_THRESHOLDS:
            eligible = np.arange(1, n + 1) / n <= threshold
            selected_sets.append(coalitions[np.flatnonzero(eligible)[-1]][:sum(eligible)].tolist()
                                 if eligible.any() else [])
        direct = explainer._native(selected_sets).cpu().numpy()
        np.testing.assert_allclose(direct, evaluation.logits_neg, atol=1e-6, rtol=1e-6)
        assert np.isfinite(evaluation.fidelity_plus_logit).all()
        # Hooks must be removed even when the underlying model raises.
        original_forward = model.forward
        def fail(*args, **kwargs):
            raise RuntimeError("injected audit failure")
        model.forward = fail
        try:
            try:
                explainer._native([()], capture=True)
                raise AssertionError("Expected injected failure")
            except RuntimeError as error:
                assert str(error) == "injected audit failure"
            assert not model.backbone.projectors[0]._forward_hooks
        finally:
            model.forward = original_forward
    report.update(status="PASS", kind="synthetic_port_audit_not_benchmark",
                  evaluated_budget_points=len(native.SPARSITY_THRESHOLDS),
                  native_mask_evaluation_max_error=float(np.max(abs(direct - evaluation.logits_neg))),
                  model_weights_unchanged=True, hooks_removed_on_success_and_error=True,
                  candidate_sha256=sha256(Path(__file__).with_name("ours.py")))
    output = ROOT / "runs/ours_native_audit"
    output.mkdir(exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
