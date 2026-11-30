"""Compile a Python graph with MLIR-TensorRT and run the saved Executor binary."""

import argparse
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/gputoy"))
sys.path.insert(0, str(ROOT / "examples"))

from gputoy.stablehlo import emit_stablehlo, stablehlo_input_names
from matmul import build_matmul
from mlp import build_mlp


def make_fixture(model):
    # Small integer-valued f32 inputs are exactly representable on the GPU.
    rng = np.random.default_rng(42)
    if model == "matmul":
        graph = build_matmul()
        shapes = {"a": (16, 32), "b": (32, 8)}
    else:
        graph = build_mlp()
        shapes = {"x": (8, 16), "w1": (16, 32), "b1": (32,),
                  "w2": (32, 8), "b2": (8,)}

    feeds = {name: rng.integers(-2, 3, size=shape).astype(np.float32)
             for name, shape in shapes.items()}
    if model == "matmul":
        expected = feeds["a"] @ feeds["b"]
    else:
        hidden = np.maximum(feeds["x"] @ feeds["w1"] + feeds["b1"], 0)
        expected = hidden @ feeds["w2"] + feeds["b2"]
        if not np.any(expected < 0):
            raise AssertionError("the MLP fixture must exercise signed outputs")
    inputs = [feeds[name] for name in stablehlo_input_names(graph)]
    return graph, inputs, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["matmul", "mlp"], default="matmul")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "mtrt",
                        help="parent directory for a fresh run and its IR dumps")
    parser.add_argument("--compiler", help="path to mlir-tensorrt-compiler")
    parser.add_argument("--emit-only", action="store_true",
                        help="write the StableHLO input and stop before compilation")
    args = parser.parse_args()

    graph, inputs, expected = make_fixture(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=args.model + "-", dir=args.output)).resolve()
    source = folder / "input.stablehlo.mlir"
    source.write_text(emit_stablehlo(graph), encoding="utf-8")
    print(f"StableHLO: {source}", flush=True)
    if args.emit_only:
        return

    from gputoy.mtrt import compile_stablehlo, find_tensorrt_ir, run_executable

    binary = folder / "model.rtexe"
    dumps = folder / "passes"
    compile_stablehlo(source, binary, compiler=args.compiler, dump_dir=dumps)
    ir = find_tensorrt_ir(dumps)
    if ir is None:
        raise RuntimeError(f"missing tensorrt.matrix_multiply in compiler dumps: {dumps}")
    shutil.copyfile(ir, folder / "tensorrt-stage.mlir")
    actual = run_executable(binary, *inputs)
    if actual.shape != expected.shape or actual.dtype != np.float32:
        raise AssertionError(f"expected {expected.shape} float32, got {actual.shape} {actual.dtype}")
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    print(f"PASS {args.model}: {actual.size} Executor outputs match NumPy.")
    print(f"TensorRT IR: {folder / 'tensorrt-stage.mlir'}")
    print(f"Executable: {binary}")


if __name__ == "__main__":
    main()
