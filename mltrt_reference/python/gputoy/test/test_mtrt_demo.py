"""CPU checks for the inputs and signed output contract of the GPU demos."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "demo"))

from gputoy.stablehlo import emit_stablehlo
from verify_mtrt import make_fixture


class MtrtDemoTests(unittest.TestCase):
    def test_rectangular_gemm_contract(self):
        graph, inputs, expected = make_fixture("matmul")
        self.assertEqual(graph.shape, (16, 8))
        lhs, rhs = inputs
        np.testing.assert_array_equal(expected, lhs @ rhs)

    def test_final_bias_preserves_negative_values(self):
        graph, inputs, expected = make_fixture("mlp")
        x, w1, b1, w2, b2 = inputs
        self.assertEqual(graph.op, "add_bias")
        self.assertEqual(graph.inputs[0].inputs[0].op, "relu")
        self.assertEqual(emit_stablehlo(graph).count('"stablehlo.maximum"'), 1)
        np.testing.assert_array_equal(expected, np.maximum(x @ w1 + b1, 0) @ w2 + b2)
        self.assertTrue(np.any(expected < 0))
