import shutil
import subprocess
import unittest

from gputoy import Tensor, relu
from gputoy.stablehlo import emit_stablehlo, stablehlo_input_names


def _mlp():
    x = Tensor("input matrix", (3, 5))
    w1 = Tensor("w1", (5, 7))
    b1 = Tensor("b1", (7,))
    w2 = Tensor("w2", (7, 2))
    return relu(x @ w1 + b1) @ w2


class StableHLOTests(unittest.TestCase):
    def test_rectangular_mlp_signature_and_bias_axis(self):
        result = _mlp()
        ir = emit_stablehlo(result, entry="predict")
        self.assertEqual(stablehlo_input_names(result), ("input matrix", "w1", "b1", "w2"))
        self.assertIn(
            "func.func @predict(%arg0: tensor<3x5xf32>, %arg1: tensor<5x7xf32>, "
            "%arg2: tensor<7xf32>, %arg3: tensor<7x2xf32>) -> tensor<3x2xf32>", ir,
        )
        self.assertEqual(ir.count('"stablehlo.dot_general"'), 2)
        self.assertIn("broadcast_dimensions = array<i64: 1>}", ir)
        self.assertIn('"stablehlo.maximum"', ir)

    def test_repeated_input_and_shared_operation_are_emitted_once(self):
        x = Tensor("x", (4, 4))
        square = x @ x
        result = square @ square
        self.assertEqual(stablehlo_input_names(result), ("x",))
        ir = emit_stablehlo(result)
        self.assertIn('"stablehlo.dot_general"(%arg0, %arg0)', ir)
        self.assertEqual(ir.count('"stablehlo.dot_general"'), 2)

    def test_reject_conflicting_input_names_and_invalid_entry(self):
        a = Tensor("x", (2, 3))
        b = Tensor("x", (3, 4))
        with self.assertRaisesRegex(ValueError, "distinct graph inputs"):
            emit_stablehlo(a @ b)
        with self.assertRaisesRegex(ValueError, "invalid StableHLO entry"):
            emit_stablehlo(a, entry="bad name")

    @unittest.skipUnless(shutil.which("stablehlo-opt"), "stablehlo-opt unavailable")
    def test_upstream_dialect_verifies_generated_mlp(self):
        subprocess.run(
            ["stablehlo-opt", "-", "-o", "/dev/null"],
            input=emit_stablehlo(_mlp()), text=True, check=True,
        )
