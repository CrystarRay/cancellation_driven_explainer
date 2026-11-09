import tempfile
import unittest
from pathlib import Path
import numpy as np
import native_protocol as p
from replay_kl import CachedKLReplay, native_kl
from run_native_kl import expected_panel


class NativeKLTests(unittest.TestCase):
    def test_native_kl_reverses_probability_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            helpers, _ = p.source_parts(Path(tmp))
            probabilities = np.array([.99, .8])
            logits = np.log(probabilities / (1 - probabilities))
            divergences = np.array([native_kl(helpers, .9, z) for z in logits])
            errors = abs(probabilities - .9)
            self.assertLess(errors[0], errors[1])
            self.assertGreater(divergences[0], divergences[1])
            result = expected_panel(errors, divergences, 2)
            self.assertAlmostEqual(result['kl'], divergences[1])
            self.assertAlmostEqual(result['probability_error'], errors[1])
            replay = object.__new__(CachedKLReplay)
            replay.helpers, replay.reference = helpers, .9
            replay.used, replay.states = set(), {}
            replay.cached = {i: (None, float(z)) for i, z in enumerate(logits)}
            self.assertGreater(replay.evaluate(0), replay.evaluate(1))
            self.assertEqual(replay.used, {0, 1})
            self.assertAlmostEqual(expected_panel(errors, divergences, 1)['kl'], divergences.mean())


if __name__ == '__main__':
    unittest.main()
