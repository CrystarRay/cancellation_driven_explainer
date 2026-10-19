"""Regression checks for fidelity comparability and the SHAP API bridge."""
import json
from pathlib import Path
import tempfile
import unittest

from host import sha256
from table import COMPATIBILITY, render


class TableContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = []
        for seed in range(5):
            path = Path(self.tmp.name) / str(seed)
            path.mkdir()
            record = dict(src=1, dst=2, timestamp=3.0, status="ok", fidelity=float(seed), original_logit=1.)
            (path / "ledger.jsonl").write_text(json.dumps(record) + "\n")
            manifest = {k: "same" for k in COMPATIBILITY}
            manifest.update(status="complete", target_count=1, dataset="synthetic", model="test",
                            method="ours", seed=seed, plugin_sha256="plugin", explainer_config={}, explainer_assets={},
                            ledger_sha256=sha256(path / "ledger.jsonl"))
            (path / "manifest.json").write_text(json.dumps(manifest))
            self.paths.append(path)

    def change(self, **updates):
        path = self.paths[-1] / "manifest.json"
        data = json.loads(path.read_text())
        data.update(updates)
        path.write_text(json.dumps(data))

    def test_mean_and_sample_std_across_seeds(self):
        self.assertIn("2.000 ± 1.581", render(self.paths))

    def test_incomplete_seeds_rejected(self):
        with self.assertRaisesRegex(ValueError, "needs seeds"):
            render(self.paths[:4])

    def test_different_checkpoint_rejected(self):
        self.change(checkpoint_sha256="other")
        with self.assertRaisesRegex(ValueError, "Incomparable"):
            render(self.paths)

    def test_failed_run_rejected(self):
        self.change(status="incomplete")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            render(self.paths)

    def test_provisional_checkpoint_rejected(self):
        self.change(checkpoint_stage="provisional")
        with self.assertRaisesRegex(ValueError, "Provisional checkpoint"):
            render(self.paths)

    def test_modified_ledger_rejected(self):
        (self.paths[-1] / "ledger.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "Ledger changed"):
            render(self.paths)

    def test_different_plugin_rejected(self):
        self.change(plugin_sha256="other")
        with self.assertRaisesRegex(ValueError, "implementation differs"):
            render(self.paths)

    def test_different_original_prediction_rejected(self):
        path = self.paths[-1] / "ledger.jsonl"
        record = json.loads(path.read_text())
        record["original_logit"] = 2.
        path.write_text(json.dumps(record) + "\n")
        self.change(ledger_sha256=sha256(path))
        with self.assertRaisesRegex(ValueError, "Original predictions differ"):
            render(self.paths)


class ShapBridge(unittest.TestCase):
    def test_same_as_public_shap_values_with_explicit_budget(self):
        import numpy as np
        import shap
        from shap_compat import install
        function = lambda x: x[:, 0] * x[:, 1] - x[:, 2] + .5 * x[:, 3]
        reference = shap.KernelExplainer(function, np.zeros((1, 4)))
        np.random.seed(3)
        expected = reference.shap_values(np.ones((1, 4)), nsamples=10, l1_reg=False, silent=True)
        install()
        bridged = shap.explainers.KernelExplainer(function, np.zeros((1, 4)))
        np.random.seed(3)
        actual = bridged(np.ones((1, 4)), nsamples=10, l1_reg=False, silent=True)
        np.testing.assert_allclose(actual.values, expected, atol=1e-10)
        self.assertEqual(bridged.nsamples, reference.nsamples)


if __name__ == "__main__":
    unittest.main()
