import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

from native_search import score_sets, space, choose_probes
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agop_iterative_v1'))
from search import local_predictions, surrogate_scores, proposals


class FullPoolTests(unittest.TestCase):
    def test_efficient_scoring_matches_full_feature_agop(self):
        rng = np.random.default_rng(34)
        event_features = rng.normal(size=(9, 13))
        def feature(mask):
            selected = np.array([(mask >> i) & 1 for i in range(9)])
            return np.sin(selected @ event_features)
        fitted = (rng.normal(size=(5, 13)), rng.normal(size=5), rng.normal(size=(5, 13)))
        indices, masks = space(9, 3)
        for center in (511, 7, 100):
            expected = surrogate_scores(local_predictions(center, masks, 9, feature), fitted, 2.)
            actual = np.mean((score_sets(indices, center, 9, feature, fitted) - 2.) ** 2, axis=0)
            np.testing.assert_allclose(actual, expected, atol=1e-10)
            seen = set(masks[:4])
            chosen = [masks[i] for i in choose_probes(actual, indices, masks, seen)]
            self.assertEqual(chosen, proposals(dict(zip(masks, actual)), masks, 9, seen))

    def test_masks_support_more_than_64_candidates(self):
        indices, masks = space(81, 3)
        self.assertEqual(len(masks), 85320)
        self.assertEqual(masks[-1].bit_count(), 3)
        self.assertTrue(masks[-1] & (1 << 80))


if __name__ == '__main__':
    unittest.main()
