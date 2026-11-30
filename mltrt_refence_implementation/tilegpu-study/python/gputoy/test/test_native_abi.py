"""Exercise expanded memref argument passing on a host C ABI, without a GPU."""

import ctypes as ct
from types import SimpleNamespace
import unittest

import numpy as np

from gputoy.native import _layout, _memref_args
from gputoy.language import Tensor, matmul
from gputoy.planner import make_plan


class NativeArgumentTests(unittest.TestCase):
    def test_rank_two_contiguous_slice_preserves_offset_address_and_strides(self):
        # A contiguous suballocation is legal input, even when the first byte
        # is not the allocation base. Exercise the actual pointer arithmetic.
        matrix = np.arange(12, dtype=np.float32).reshape(3, 4)[1:]
        view = SimpleNamespace(data=SimpleNamespace(ptr=matrix.ctypes.data))
        _, data, offset, rows, cols, row_stride, col_stride = _memref_args(view, matrix.shape)
        as_float = ct.cast(data, ct.POINTER(ct.c_float))
        reconstructed = [[as_float[offset.value + r * row_stride.value + c * col_stride.value]
                          for c in range(cols.value)] for r in range(rows.value)]
        np.testing.assert_array_equal(reconstructed, matrix)

    def test_square_of_same_matrix_passes_it_to_both_native_operands(self):
        a = Tensor("a", (8, 8))
        plan = make_plan(matmul(a, a), backend="tilegpu")
        step, = plan["steps"]
        a_id = plan["inputs"]["a"]
        self.assertEqual(step["inputs"], [a_id])
        _, arguments = _layout(step)
        self.assertEqual(arguments, [a_id, a_id, plan["output"]])


if __name__ == "__main__":
    unittest.main()
