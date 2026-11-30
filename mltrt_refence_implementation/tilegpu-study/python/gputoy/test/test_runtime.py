"""CPU checks for package I/O and SGEMM's column-major ABI."""
import ctypes
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gputoy.runtime import _read_package, _sgemm, run_package


class RuntimeTests(unittest.TestCase):
    def test_identity_package_preserves_values_and_rejects_wrong_feeds(self):
        with TemporaryDirectory() as tmp:
            package = {"version": 1, "inputs": {"x": "v0"}, "output": "v0",
                       "shapes": {"v0": [3, 2]}, "steps": []}
            (Path(tmp) / "manifest.json").write_text(json.dumps(package))
            view = np.arange(6, dtype=np.float32).reshape(2, 3).T
            result = run_package(tmp, {"x": view})
            np.testing.assert_array_equal(result, view)
            self.assertFalse(np.shares_memory(result, view))
            for feeds in ({"other": view}, {"x": view.astype(np.float64)}, {"x": view.T}):
                with self.assertRaises(ValueError):
                    run_package(tmp, feeds)

    def test_reject_external_artifact_even_via_symlink(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            package_dir = root / "program"
            package_dir.mkdir()
            (root / "foreign.so").touch()
            (package_dir / "code.so").symlink_to(root / "foreign.so")
            step = {"id": "s0", "inputs": ["v0"], "outputs": ["v1"],
                    "backend": "tilegpu", "artifact": "code.so"}
            plan = {"version": 1, "inputs": {"x": "v0"}, "output": "v1",
                    "shapes": {"v0": [2], "v1": [2]}, "steps": [step]}
            (package_dir / "manifest.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "outside the package"):
                _read_package(package_dir)

    def test_sgemm_layout_and_beta_using_actual_pointer_arguments(self):
        # Interpret the three pointers using the dimensions and leading
        # dimensions passed to the BLAS API, including its column-major order.
        def matrix(ptr, rows, cols, leading):
            storage = (ctypes.c_float * (leading * cols)).from_address(ptr)
            return np.ctypeslib.as_array(storage).reshape((leading, cols), order="F")[:rows]

        def column_major_gemm(handle, trans_a, trans_b, m, n, k, alpha_ptr, a_ptr,
                              lda, b_ptr, ldb, beta_ptr, c_ptr, ldc):
            self.assertEqual((trans_a, trans_b), (0, 0))
            alpha = ctypes.c_float.from_address(alpha_ptr).value
            beta = ctypes.c_float.from_address(beta_ptr).value
            a, b, c = matrix(a_ptr, m, k, lda), matrix(b_ptr, k, n, ldb), matrix(c_ptr, m, n, ldc)
            c[:] = alpha * (a @ b) + beta * c

        a = np.arange(15, dtype=np.float32).reshape(3, 5)
        b = np.arange(35, dtype=np.float32).reshape(5, 7)
        c = np.full((3, 7), 17, dtype=np.float32)
        buffers = {name: SimpleNamespace(shape=x.shape, data=SimpleNamespace(ptr=x.ctypes.data))
                   for name, x in zip(("lhs", "rhs", "out"), (a, b, c))}
        libs = SimpleNamespace(cublas=SimpleNamespace(CUBLAS_OP_N=0, sgemm=column_major_gemm))
        with patch.dict("sys.modules", {"cupy_backends.cuda.libs": libs}):
            _sgemm(0, {"inputs": ["lhs", "rhs"], "output": "out"}, buffers)
        np.testing.assert_array_equal(c, a @ b)


if __name__ == "__main__":
    unittest.main()
