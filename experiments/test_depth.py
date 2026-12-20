import unittest

import numpy as np

from .depth import evaluate, grid


class DepthTest(unittest.TestCase):
    def test_missing_zero_and_nonfinite_samples_respect_support_boundary(self):
        z = np.full((40, 80), 700.0)
        z[:8, :] = 0
        z[8, 40] = np.nan
        nodes = grid(z, "measured_z_mm", "test")
        self.assertEqual(nodes["tile:0"]["depth"]["value"], 700)
        self.assertEqual(nodes["tile:1"]["depth"], {"kind": "unknown"})

    def test_score_sign_ties_and_inclusive_band_edges(self):
        z = np.repeat(np.array([[100, 120, 200, 700]]), 40, axis=1).repeat(40, axis=0)
        scores = np.repeat(np.array([[4, 4, 2, 3]]), 40, axis=1).repeat(40, axis=0)
        self.assertEqual(evaluate(z, scores)["counts"], [[1, 2], [1, 1], [2, 3]])

    def test_quantization_does_not_count_preexisting_ties(self):
        z = np.repeat(np.array([[100, 200, 300, 400]]), 40, axis=1).repeat(40, axis=0)
        scores = np.repeat(np.array([[1, 0.99, 0.99, 0]]), 40, axis=1).repeat(40, axis=0)
        result = evaluate(z, scores)
        self.assertEqual(result["distinct_pairs"], 5)
        self.assertEqual(result["new_ties"], {"4": 2, "8": 0})
