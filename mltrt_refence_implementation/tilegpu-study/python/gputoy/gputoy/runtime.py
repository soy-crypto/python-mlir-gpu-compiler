"""Execute a trusted, locally compiled package on the current CUDA device.

A package can contain native shared libraries and TensorRT engines. Load only
packages you would execute as native programs. Feed arrays are host float32
NumPy arrays; intermediate buffers stay on the GPU.
"""

import json
from pathlib import Path

import numpy as np


def _artifact_path(directory, filename):
    if not isinstance(filename, str) or not filename or Path(filename).is_absolute():
        raise ValueError("A compiled step requires a relative artifact filename")
    path = (directory / filename).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f"Artifact is outside the package: {filename}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing package artifact: {filename}")
    return path


def _check_shapes(shapes):
    for value_id, dimensions in shapes.items():
        valid = isinstance(dimensions, list) and dimensions and all(
            type(size) is int and size > 0 for size in dimensions
        )
        if not valid:
            raise ValueError(f"{value_id} requires a static shape with positive dimensions")


def _check_step_buffers(step, available, shapes):
    step_id = step["id"]
    if not set(step["inputs"]).issubset(available):
        raise ValueError(f"{step_id} reads an unavailable buffer")
    outputs = set(step["outputs"])
    if not outputs or outputs.intersection(available):
        raise ValueError(f"{step_id} needs new output buffers")
    if not outputs.issubset(shapes):
        raise ValueError(f"{step_id} has an output with no shape")


def _check_cublas_step(step, shapes):
    step_id = step["id"]
    ops = step["ops"]
    if len(ops) != 1 or ops[0]["op"] != "matmul":
        raise ValueError(f"{step_id} must contain one cuBLAS matrix multiply")
    matmul = ops[0]
    if len(matmul["inputs"]) != 2 or set(matmul["inputs"]) != set(step["inputs"]):
        raise ValueError(f"{step_id} must bind both matrix operands")
    if step["outputs"] != [matmul["output"]]:
        raise ValueError(f"{step_id} must bind the matrix product")

    lhs, rhs = (shapes[value_id] for value_id in matmul["inputs"])
    if len(lhs) != 2 or len(rhs) != 2:
        raise ValueError(f"{step_id} requires two matrices")
    rows, inner = lhs
    rhs_rows, columns = rhs
    if inner != rhs_rows or shapes[matmul["output"]] != [rows, columns]:
        raise ValueError(f"{step_id} has incompatible dimensions for cuBLAS SGEMM")
    if max(rows, inner, columns) > 2**31 - 1:
        raise ValueError(f"{step_id} dimensions exceed the cuBLAS SGEMM integer limit")


def _read_package(directory):
    plan = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    version = plan.get("version")
    if type(version) is not int or version != 1:
        raise ValueError(f"Unsupported package version: {version!r}")

    shapes = plan["shapes"]
    _check_shapes(shapes)
    available = set(plan["inputs"].values())
    if not available.issubset(shapes):
        raise ValueError("Missing input shape in package")

    artifacts = {}
    step_ids = set()
    for step in plan["steps"]:
        step_id = step["id"]
        if step_id in step_ids:
            raise ValueError(f"Duplicate step: {step_id}")
        step_ids.add(step_id)
        _check_step_buffers(step, available, shapes)

        backend = step["backend"]
        if backend in ("tilegpu", "tensorrt"):
            artifacts[step_id] = _artifact_path(directory, step.get("artifact"))
        elif backend == "cublas":
            _check_cublas_step(step, shapes)
        else:
            raise ValueError(f"Unknown backend: {backend}")
        available.update(step["outputs"])

    if plan["output"] not in available:
        raise ValueError("The program output has no producer")
    return plan, artifacts


def _sgemm(handle, op, buffers):
    from cupy_backends.cuda.libs import cublas

    a, b = (buffers[name] for name in op["inputs"])
    c = buffers[op["output"]]
    m, k = a.shape
    n = b.shape[1]
    alpha = np.array(1, dtype=np.float32)
    beta = np.array(0, dtype=np.float32)
    # cuBLAS sees the C-contiguous matrices transposed: C.T = B.T @ A.T.
    # CuPy's sgemm binds the handle to the current CuPy stream before enqueue.
    cublas.sgemm(handle, cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N,
                 n, m, k, alpha.ctypes.data, b.data.ptr, n, a.data.ptr, k,
                 beta.ctypes.data, c.data.ptr, n)


def run_package(directory, feeds):
    """Load a package, run its host plan in order, and return an independent NumPy array."""
    plan, artifacts = _read_package(Path(directory).resolve())
    if set(feeds) != set(plan["inputs"]):
        raise ValueError(f"Expected input names {sorted(plan['inputs'])}, got {sorted(feeds)}")
    host_inputs = {}
    shapes = plan["shapes"]
    for name, value_id in plan["inputs"].items():
        value = np.asarray(feeds[name])
        if value.dtype != np.float32 or value.shape != tuple(shapes[value_id]):
            raise ValueError(f"{name} requires float32 input with shape {tuple(shapes[value_id])}")
        host_inputs[value_id] = value
    if not plan["steps"]:
        return host_inputs[plan["output"]].copy(order="C")

    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError("Running a GPU package requires CuPy built for your CUDA installation") from exc

    stream = cp.cuda.get_current_stream()
    buffers = {}
    engines = []
    blas_handle = None
    try:
        for name, value in host_inputs.items():
            buffers[name] = cp.asarray(value, order="C")
        for step in plan["steps"]:
            for name in step["outputs"]:
                buffers[name] = cp.empty(shapes[name], dtype=cp.float32, order="C")
            if step["backend"] == "tilegpu":
                from .native import run_kernel
                run_kernel(step, shapes, artifacts[step["id"]], buffers, stream)
            elif step["backend"] == "tensorrt":
                from .trt_backend import load_engine, run_engine
                engine = load_engine(artifacts[step["id"]])
                engines.append(engine)
                run_engine(engine, step, shapes, buffers, stream)
            else:
                if blas_handle is None:
                    from cupy_backends.cuda.libs import cublas
                    # A private handle starts in host pointer mode for alpha and beta.
                    blas_handle = cublas.create()
                _sgemm(blas_handle, step["ops"][0], buffers)
        return cp.asnumpy(buffers[plan["output"]], stream=stream)
    finally:
        # Even after an exception, engine contexts and device buffers must
        # outlive all previously enqueued work.
        try:
            stream.synchronize()
        finally:
            if blas_handle is not None:
                cublas.destroy(blas_handle)
