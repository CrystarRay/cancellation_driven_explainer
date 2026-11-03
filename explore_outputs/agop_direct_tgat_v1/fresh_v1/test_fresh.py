import unittest

import numpy as np

from run_fresh import recovered_ids


class FreshChecks(unittest.TestCase):
    def test_target_inventory_handles_repository_schemas(self):
        value = {"cases":[{"target":{"event_id":11}}, {"target":[1.,2.,3.,12.]},
                          {"target_event_id":13}], "pilot_excluded_target_ids":[14,15],
                 "event_ids":[16], "candidates":[99,100]}
        self.assertEqual(recovered_ids(value),{11,12,13,14,15,16})

    def test_equal_cost_aggregations_can_have_different_rankings(self):
        gradients = np.array([[1.,.6],[0.,.6]])
        # Event 0 has larger squared sensitivity; event 1 has larger mean
        # absolute sensitivity, despite sharing exactly the same gradients.
        self.assertEqual(int(np.argmax((gradients**2).mean(axis=0))),0)
        self.assertEqual(int(np.argmax(abs(gradients).mean(axis=0))),1)


if __name__ == "__main__": unittest.main()
