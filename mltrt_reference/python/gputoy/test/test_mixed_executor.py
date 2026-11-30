"""Verify the real mixed IR on hosts with the compiler tools, even without a GPU."""

import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "integration"))
sys.path.insert(0, str(ROOT / "examples"))

from gputoy import Tensor, emit_stablehlo
from mixed_executor import rewrite_first_gemm
from mlp import build_mlp


class MixedIRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from mlir_tensorrt.compiler import ir
        except (ImportError, OSError):
            raise unittest.SkipTest("requires MLIR-TensorRT compiler Python bindings")
        cls.ir = ir
        cls.opt = shutil.which(os.environ.get("TILEGPU_OPT", "tilegpu-opt"))
        if not cls.opt:
            raise unittest.SkipTest("requires a built tilegpu-opt")

    def test_first_dot_becomes_a_real_tilegpu_kernel(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            mixed = rewrite_first_gemm(emit_stablehlo(build_mlp()), folder, self.opt)
            self.assertIn("gpu.launch", (folder / "selected.gpu.mlir").read_text())
            self.assertEqual(mixed.count("kernel.call "), 1)
            self.assertEqual(mixed.count("stablehlo.dot_general"), 1)
            self.assertEqual(mixed.count("gpu.barrier"), 2)
            with self.ir.Context():
                self.ir.Module.parse(mixed).operation.verify()

    def test_partial_tile_cannot_use_the_custom_kernel(self):
        graph = Tensor("x", (8, 5)) @ Tensor("w", (5, 8))
        with TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "no eligible"):
            rewrite_first_gemm(emit_stablehlo(graph), Path(tmp), self.opt)
