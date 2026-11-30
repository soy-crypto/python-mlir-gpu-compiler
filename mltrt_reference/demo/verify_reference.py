"""Build real GPU packages and check numerical results against NumPy.

Run from the repository root:
    python3 demo/verify_reference.py --sm sm_86 --llvm-dir /path/to/llvm/build

Each invocation keeps its packages, lowered IR, and inputs under --output.
Use --only to run a single milestone. Failures exit with a nonzero status.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PATH = ROOT / "python" / "gputoy"
sys.path.insert(0, str(PACKAGE_PATH))
sys.path.insert(0, str(ROOT / "examples"))

from gputoy.codegen import emit_ir
from gputoy.compiler import compile_program
from gputoy.language import Tensor, relu
from gputoy.runtime import run_package
from mlp import build_mlp


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sample(**shapes):
    rng = np.random.default_rng(42)
    return {name: rng.integers(-2, 3, size=shape).astype(np.float32)
            for name, shape in shapes.items()}


def agree(result, expected):
    require(result.shape == expected.shape and result.dtype == np.float32,
            f"unexpected output shape or type: {result.shape}, {result.dtype}")
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def gemm_graph(m, k, n):
    a = Tensor("a", (m, k))
    b = Tensor("b", (k, n))
    return a @ b, sample(a=a.shape, b=b.shape)


def biased_relu_graph(m, k, n):
    product, feeds = gemm_graph(m, k, n)
    bias = Tensor("bias", (n,))
    # Each column gets a distinct bias. Both signs exercise the ReLU.
    feeds["bias"] = np.arange(n, dtype=np.float32) - n // 2
    return product, relu(product + bias), feeds


def expected_relu(feeds):
    biased = feeds["a"] @ feeds["b"] + feeds["bias"]
    require(np.any(biased > 0) and np.any(biased < 0), "expected mixed signs")
    return np.maximum(biased, 0)


def launch_geometry(ir):
    # Read the sizes supplied at the actual launch, independent of SSA names.
    ssa = r"%[\w.$-]+"
    constants = dict(re.findall(rf"({ssa})\s*=\s*arith.constant\s+([0-9]+)\s*:\s*index", ir))
    launch = re.findall(r"gpu\.launch\s+blocks\([^)]*\)\s+in\s*\(([^)]*)\)"
                        r"\s+threads\([^)]*\)\s+in\s*\(([^)]*)\)", ir)
    require(len(launch) == 1, f"expected exactly one GPU launch; found {len(launch)}")
    return tuple(tuple(int(constants[x]) for x in re.findall(rf"=\s*({ssa})", dims))
                 for dims in launch[0])


def read_steps(package):
    return json.loads((package / "manifest.json").read_text())["steps"]


def build(graph, package, config, **options):
    compile_program(graph, package, sm=config.sm, llvm_dir=config.llvm_dir,
                    tilegpu_opt=config.tilegpu_opt, **options)
    return read_steps(package)


def single_native_ir(steps, package):
    require([s["backend"] for s in steps] == ["tilegpu"], f"expected one TileGPU step: {steps}")
    return (package / steps[0]["artifact"]).with_suffix(".gpu.mlir").read_text()


def frontend(config, folder):
    tilegpu_opt = config.tilegpu_opt or os.environ.get("TILEGPU_OPT") or ROOT / "build-reference" / "tilegpu-opt"
    product, graph, _ = biased_relu_graph(16, 32, 8)
    straight = emit_ir(product)
    for name, ir in (("gemm", straight), ("graph", emit_ir(graph))):
        path = folder / f"frontend-{name}.mlir"
        path.write_text(ir)
        subprocess.run([str(tilegpu_opt), str(path), "-o", os.devnull], check=True)
    # Both replacements affect function argument and operation types consistently.
    invalid = {"inner dimensions": straight.replace("memref<32x8xf32>", "memref<24x8xf32>"),
               "tile": straight.replace("array<i64: 8, 8>", "array<i64: 7, 7>")}
    for description, ir in invalid.items():
        require(ir != straight, f"fixture did not exercise invalid {description}")
        checked = subprocess.run([str(tilegpu_opt), "-"], input=ir, text=True, capture_output=True)
        require(checked.returncode != 0 and "error:" in checked.stderr and "tilegpu.gemm" in checked.stderr,
                f"expected a GEMM diagnostic for {description}: {checked.stderr}")
    print("PASS frontend: both functions parse; invalid inner dimensions and tiles are rejected.")


def tiled(config, folder):
    graph, feeds = gemm_graph(64, 64, 64)
    for tile in (8, 16):
        package = folder / f"tile-{tile}"
        steps = build(graph, package, config, backend="tilegpu", tile=tile)
        grid, block = launch_geometry(single_native_ir(steps, package))
        require((grid, block) == ((64 // tile, 64 // tile, 1), (tile, tile, 1)),
                f"incorrect launch geometry: {grid}, {block}")
        agree(run_package(package, feeds), feeds["a"] @ feeds["b"])
        print(f"PASS tiled GEMM {tile}×{tile}: grid={grid}, threads/block={block}; matches NumPy.")


def fused(config, folder):
    product, activated, feeds = biased_relu_graph(16, 16, 16)
    expected = expected_relu(feeds)
    package = folder / "fused"
    steps = build(activated, package, config, backend="tilegpu")
    ir = single_native_ir(steps, package)
    launch_geometry(ir)
    require("memref.alloc(" not in ir and "memref.alloca(" not in ir,
            "unexpected intermediate materialization in fused MLIR")
    agree(run_package(package, feeds), expected)

    # The matrix product feeds the bias and the final multiplication directly.
    shared_package = folder / "shared-product"
    build(product @ activated, shared_package, config, backend="tilegpu")
    agree(run_package(shared_package, feeds), (feeds["a"] @ feeds["b"]) @ expected)
    print("PASS fusion: one GPU launch; shared raw GEMM remains correct.")


def check_overwrite(package, feeds, expected):
    # The public runner allocates its output. Call the same GPU wrappers
    # with a known nonzero C to detect an accidental accumulation.
    import cupy as cp
    from cupy_backends.cuda.libs import cublas as blas
    from gputoy.native import run_kernel
    from gputoy.runtime import _sgemm

    plan = json.loads((package / "manifest.json").read_text())
    stream = cp.cuda.get_current_stream()
    buffers = {plan["inputs"][name]: cp.asarray(x) for name, x in feeds.items()}
    buffers[plan["output"]] = cp.full(expected.shape, 5, dtype=cp.float32)
    step = plan["steps"][0]
    if step["backend"] == "tilegpu":
        run_kernel(step, plan["shapes"], package / step["artifact"], buffers, stream)
    else:
        handle = blas.create()
        try:
            _sgemm(handle, step["ops"][0], buffers)
            stream.synchronize()
        finally:
            blas.destroy(handle)
    agree(cp.asnumpy(buffers[plan["output"]]), expected)


def cublas(config, folder):
    graph, feeds = gemm_graph(32, 48, 64)
    expected = feeds["a"] @ feeds["b"]
    for backend in ("tilegpu", "cublas"):
        package = folder / f"rectangular-{backend}"
        steps = build(graph, package, config, backend=backend)
        require([s["backend"] for s in steps] == [backend], f"unexpected {backend} dispatch")
        agree(run_package(package, feeds), expected)

        check_overwrite(package, feeds, expected)
    print("PASS rectangular GEMM: TileGPU and cuBLAS overwrite nonzero C and match NumPy.")


def run_in_fresh_process(package, feeds, folder):
    feeds_path = folder / f"{package.name}-inputs.npz"
    result_path = folder / f"{package.name}-result.npy"
    np.savez(feeds_path, **feeds)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE_PATH), env.get("PYTHONPATH")]))
    runner = """\
import sys
import numpy as np
from gputoy.runtime import run_package

package, inputs_path, result_path = sys.argv[1:]
with np.load(inputs_path, allow_pickle=False) as feeds:
    result = run_package(package, feeds)
np.save(result_path, result, allow_pickle=False)
"""
    subprocess.run([sys.executable, "-c", runner, package, feeds_path, result_path],
                   check=True, env=env)
    return np.load(result_path, allow_pickle=False)


def check_engine(step, package, operations):
    require(step["backend"] == "tensorrt", f"expected a TensorRT region: {step}")
    require([op["op"] for op in step["ops"]] == operations, f"unexpected TensorRT operations: {step}")
    require((package / step["artifact"]).stat().st_size > 0, "empty TensorRT engine")


def engine(config, folder):
    _, graph, feeds = biased_relu_graph(16, 32, 8)
    package = folder / "engine"
    steps = build(graph, package, config, backend="auto")
    require(len(steps) == 1, f"expected one TensorRT region: {steps}")
    check_engine(steps[0], package, ["matmul", "add_bias", "relu"])
    agree(run_in_fresh_process(package, feeds, folder), expected_relu(feeds))
    print("PASS engine: reloaded matmul, column bias, and ReLU in one TensorRT engine; matches NumPy.")


def mixed(config, folder):
    _, graph, feeds = biased_relu_graph(16, 32, 8)
    package = folder / "mixed"
    steps = build(graph, package, config, backend="auto", fallback_ops=("relu",))
    require(len(steps) == 2, f"expected an engine and a fallback: {steps}")
    region, fallback = steps
    check_engine(region, package, ["matmul", "add_bias"])
    require(fallback["backend"] == "tilegpu" and [op["op"] for op in fallback["ops"]] == ["relu"],
            f"expected a native ReLU fallback: {fallback}")
    biased_output = region["ops"][-1]["output"]
    require(region["outputs"] == fallback["inputs"] == [biased_output],
            "expected the engine to supply the biased product to the fallback")
    agree(run_in_fresh_process(package, feeds, folder), expected_relu(feeds))
    print("PASS mixed: reloaded TensorRT matmul and bias, then ran TileGPU ReLU; matches NumPy.")


def mlp(config, folder):
    graph = build_mlp()
    feeds = sample(x=(8, 16), w1=(16, 32), b1=(32,), w2=(32, 8), b2=(8,))
    hidden = np.maximum(feeds["x"] @ feeds["w1"] + feeds["b1"], 0)
    expected = hidden @ feeds["w2"] + feeds["b2"]
    require(np.any(expected < 0), "use a fixture with negative final outputs")
    hidden_ops = ["matmul", "add_bias", "relu"]
    final_ops = ["matmul", "add_bias"]

    package = folder / "mlp-tilegpu"
    steps = build(graph, package, config, backend="tilegpu")
    expected_groups = [hidden_ops, ["matmul"], ["add_bias"]]
    require([[op["op"] for op in step["ops"]] for step in steps] == expected_groups,
            "expected a fused hidden layer, a second GEMM and an output bias")
    for step in steps:
        launch_geometry(single_native_ir([step], package))
    hidden_id, = steps[0]["outputs"]
    require(steps[1]["ops"][0]["inputs"][0] == hidden_id, "layer 2 must read layer 1's output")
    agree(run_package(package, feeds), expected)

    package = folder / "mlp-tensorrt"
    steps = build(graph, package, config, backend="auto")
    require(len(steps) == 1, "expected both layers in one TensorRT engine")
    check_engine(steps[0], package, hidden_ops + final_ops)
    agree(run_in_fresh_process(package, feeds, folder), expected)
    print("PASS two-layer MLP: TileGPU output and reloaded TensorRT output match NumPy.")


def main():
    checks = {"frontend": frontend, "tiled": tiled, "fused": fused, "cublas": cublas,
              "engine": engine, "mixed": mixed, "mlp": mlp}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=checks, help="run one group of acceptance tests")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "reference-runs")
    parser.add_argument("--llvm-dir", type=Path)
    parser.add_argument("--tilegpu-opt", type=Path)
    parser.add_argument("--sm", default="sm_86", help="GPU architecture, e.g. sm_80")
    config = parser.parse_args()
    config.output.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="verify-", dir=config.output.resolve()))
    print(f"Artifacts: {folder}", flush=True)
    for check in ([checks[config.only]] if config.only else checks.values()):
        check(config, folder)


if __name__ == "__main__":
    main()
