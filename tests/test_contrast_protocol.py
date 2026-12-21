import unittest

from benchmarks.summarize_contrast import TASKS, validate


class PairedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(task=t, init=i, seed=100 + (i == 9), success=False, termination="step_limit",
                 steps=220 if t.startswith("libero_10:") else 185, max_eef_disp_m=.2)
            for t in TASKS for i in (3, 9)
        ]
        self.data = dict(image_size=128, execute=4, domain_id=4, episodes=self.rows)

    def test_paired_coverage(self):
        self.assertEqual(len(validate("before", self.data)), 16)
        self.rows[1] = self.rows[0]
        with self.assertRaises(ValueError):
            validate("after", self.data)

    def test_incomplete_timeout(self):
        self.rows[0]["steps"] -= 1
        with self.assertRaises(ValueError):
            validate("after", self.data)

    def test_wrong_seed(self):
        self.rows[1]["seed"] = 100
        with self.assertRaises(ValueError):
            validate("after", self.data)
