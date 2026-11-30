"""Exercise a serialized TensorRT region exposing both an intermediate and its consumer."""

import tempfile
import unittest
from pathlib import Path

from gputoy.trt_backend import build_engine, load_engine, run_engine


def has_gpu_stack():
    try:
        import cupy as cp
        import tensorrt
        return cp.cuda.runtime.getDeviceCount() > 0
    except (ImportError, OSError, RuntimeError):
        return False


@unittest.skipUnless(has_gpu_stack(), "requires CuPy, TensorRT, and a CUDA device")
class TensorRTEngineTest(unittest.TestCase):
    def test_fanout_and_column_bias(self):
        import cupy as cp
        import numpy as np

        shapes = {"a": (2, 3), "b": (3, 4), "bias": (4,), "m": (2, 4), "y": (2, 4), "z": (2, 4)}
        step = {
            "id": "s0",
            "backend": "tensorrt",
            "inputs": ["a", "b", "bias"],
            "outputs": ["m", "z"],
            "ops": [
                {"op": "matmul", "inputs": ["a", "b"], "output": "m"},
                {"op": "add_bias", "inputs": ["m", "bias"], "output": "y"},
                {"op": "relu", "inputs": ["y"], "output": "z"},
            ],
        }
        a = np.array([[1, -2, 3], [-2, -1, 1]], dtype=np.float32)
        b = np.arange(12, dtype=np.float32).reshape(3, 4) - 4
        bias = np.array([2, -20, 4, -30], dtype=np.float32)
        stream = cp.cuda.Stream(non_blocking=True)
        with tempfile.TemporaryDirectory() as directory, stream:
            filename = build_engine(step, shapes, directory)
            loaded = load_engine(Path(directory) / filename)
            buffers = {"a": cp.asarray(a), "b": cp.asarray(b), "bias": cp.asarray(bias)}
            buffers.update({key: cp.empty(shapes[key], dtype=cp.float32) for key in step["outputs"]})
            run_engine(loaded, step, shapes, buffers, stream)
            stream.synchronize()
            np.testing.assert_array_equal(buffers["m"].get(), a @ b)
            np.testing.assert_array_equal(buffers["z"].get(), np.maximum(a @ b + bias, 0))
