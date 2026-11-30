import unittest

from gputoy import Tensor, relu
from gputoy.codegen import emit_ir


class FrontendTests(unittest.TestCase):
    def test_rectangular_product_and_column_bias(self):
        a = Tensor("a", (16, 32))
        b = Tensor("b", (32, 8))
        product = a @ b
        self.assertEqual(product.shape, (16, 8))
        self.assertIn('"tilegpu.gemm"', emit_ir(product))
        ir = emit_ir(relu(product + Tensor("bias", (8,))))
        self.assertIn("linalg.matmul", ir)
        self.assertIn("affine_map<(i, j) -> (j)>", ir)
        with self.assertRaisesRegex(ValueError, "bias shape"):
            product + Tensor("row_bias", (16,))
        with self.assertRaisesRegex(ValueError, "inner dimensions"):
            b @ a

    def test_reject_tiles_that_would_make_an_invalid_gpu_launch(self):
        a = Tensor("a", (64, 64))
        b = Tensor("b", (64, 64))
        for tile in (0, 7, 64):
            with self.subTest(tile=tile), self.assertRaises(ValueError):
                emit_ir(a @ b, tile_size=tile)
