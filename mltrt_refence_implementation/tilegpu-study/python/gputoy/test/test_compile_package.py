import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from gputoy import Tensor, compile_program, matmul, relu


class PackageTest(unittest.TestCase):
    def test_unaligned_cublas_package_serializes_without_tile_alignment(self):
        a, b = Tensor("a", (5, 7)), Tensor("b", (7, 3))
        with TemporaryDirectory() as temp:
            destination = Path(temp) / "program"
            compile_program(matmul(a, b), destination, backend="cublas")
            manifest = json.loads((destination / "manifest.json").read_text())
            self.assertEqual([s["backend"] for s in manifest["steps"]], ["cublas"])
            self.assertIn("linalg.matmul", (destination / "source.mlir").read_text())
            original = (destination / "manifest.json").read_bytes()
            with self.assertRaises(FileExistsError):
                compile_program(a, destination)
            self.assertEqual(original, (destination / "manifest.json").read_bytes())

    def test_partial_build_does_not_publish_or_overwrite(self):
        a, b = Tensor("a", (8, 8)), Tensor("b", (8, 8))
        with TemporaryDirectory() as temp:
            package = Path(temp) / "mixed"
            with patch("gputoy.trt_backend.build_engine", return_value="s0.plan"), \
                 patch("gputoy.native.build_kernel", side_effect=RuntimeError("toolchain error")):
                with self.assertRaisesRegex(RuntimeError, "toolchain"):
                    compile_program(relu(matmul(a, b)), package, fallback_ops=("relu",))
            self.assertFalse(package.exists())
            self.assertEqual(list(Path(temp).iterdir()), [])
