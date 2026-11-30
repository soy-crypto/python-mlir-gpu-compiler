# Rebuild it yourself

Start a practice branch or an empty working directory beside the reference. For each milestone, read the test, predict its output, write your implementation, and then compare your code with the reference. You can begin the first exercise with Python alone.

## Trace one graph

Open `demo/inspect_compiler.py`. The shapes are `(16, 32)`, `(32, 8)`, and `(8,)`. Choose output element `[2, 3]`. It takes 32 products from row 2 of A and column 3 of B, adds `bias[3]`, then applies ReLU.

1. In `language.py`, implement tensor shape checks and record each tensor's producer. In `codegen.py`, emit both expressions. Why must the Linalg matmul destination start at zero?
2. For one output thread, identify its block, its shared-memory loads and the accumulator it keeps across K tiles. Predict how changing tile 8 to tile 16 changes the block count.
3. Find where the bias and ReLU can run after the last K tile. Give the raw product a second consumer. Which temporary must survive?
4. Write down the operands, leading dimensions and `beta` for a rectangular SGEMM. cuBLAS sees the row-major arrays as column-major transposes, so form Cᵀ by multiplying Bᵀ by Aᵀ. Use `beta=0` to overwrite C.
5. Remove the ReLU fallback rule in the inspection demo. Predict how many operations the engine will contain. Restore the rule and list the buffer IDs crossing the boundary.
6. Compile the mixed program, close the compiling process and run it again from the saved artifacts. Which files does the runner need, and which are useful only for inspecting the lowering?

## Run the CPU checks

From the project root, with NumPy installed:

```bash
export PYTHONPATH="$PWD/python/gputoy${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest discover -s python/gputoy/test -p 'test_*.py' -v
```

These tests exercise partitioning, shared values, package creation, runtime validation and argument layout. The TensorRT integration test requires an NVIDIA GPU. A skipped device test still needs a hardware run.

## Build the native compiler

Use Linux, a C++17 compiler, CMake, and an LLVM/MLIR build with its development files, NVPTX support and MLIR's CUDA runner library. Set `LLVM_DIR` to that build or installation prefix. It must contain `bin/mlir-opt`, `bin/mlir-translate`, `bin/llc`, `lib/cmake/mlir/` and `lib/libmlir_cuda_runtime.so`.

```bash
export LLVM_DIR=/root/llvm-project/build   # use the path on your machine
cmake -S . -B build-reference -DMLIR_DIR="$LLVM_DIR/lib/cmake/mlir"
cmake --build build-reference --target tilegpu-opt -j
export TILEGPU_OPT="$PWD/build-reference/tilegpu-opt"
python3 python/gputoy/test/check_native.py "$TILEGPU_OPT"
```

The last command exercises the real C++ verifier and fusion legality checks. It needs the native build but no GPU.

## Run the six acceptance checks

Use one NVIDIA GPU exposed as logical device 0, a compatible CUDA toolkit and driver, cuBLAS, CuPy for your CUDA version, and TensorRT 10.x with its Python package. Set `--sm` to match the device (`sm_86` for the project's RTX A3000 Laptop GPU, `sm_80` for an A100).

```bash
python3 demo/verify_reference.py --llvm-dir "$LLVM_DIR" --tilegpu-opt "$TILEGPU_OPT" --sm sm_86
```

For one milestone, add `--only frontend`, `tiled`, `fused`, `cublas`, `engine`, or `mixed` (for example, `--only mixed`). The script prints its output directory. Each compiled package contains a host plan in `manifest.json`, the input MLIR, and the artifacts selected for its backend. A cuBLAS call is described entirely by the manifest. A TensorRT region has a serialized engine. A native kernel has a shared library and its lowered GPU IR.

## Rebuild the two-layer MLP

In `examples/mlp.py`, use the first layer's result as the second layer's input:

```python
hidden = relu(x @ w1 + b1)
output = hidden @ w2 + b2
```

Predict the hidden buffer shape before running `python3 examples/mlp.py`. With eight input examples, the first layer writes an 8×32 activation. In the TileGPU plan, the second GEMM reads that buffer, then a standalone bias kernel produces the signed output. In the TensorRT plan, the activation stays inside the engine.

After the GPU setup above, run `python3 demo/verify_reference.py --only mlp --sm sm_86` (change the architecture for your device). It checks both GPU paths against NumPy, including reloading the serialized TensorRT engine in a fresh process. The full acceptance command includes this example after the six milestones.

## Use the Python API on your GPU

With the environment set up as above, this compiles and runs the same graph as the inspection demo. Use a new package directory for each compilation.

```python
import numpy as np
from gputoy import Tensor, compile_program, relu
from gputoy.runtime import run_package

a = Tensor("a", (16, 32))
b = Tensor("b", (32, 8))
bias = Tensor("bias", (8,))
result = relu(a @ b + bias)
package = compile_program(result, "linear.gputoy", fallback_ops=("relu",), sm="sm_86")

rng = np.random.default_rng(7)
feeds = {t.name: rng.standard_normal(t.shape).astype(np.float32) for t in (a, b, bias)}
expected = np.maximum(feeds["a"] @ feeds["b"] + feeds["bias"], 0)
actual = run_package(package, feeds)
np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
```

The runtime keeps intermediate buffers on the device and synchronizes at native-kernel boundaries. Load trusted packages on a compatible GPU and runtime. The native GEMM path uses square tiles dividing M, N and K. TensorRT and cuBLAS can handle rectangular shapes that do not meet those tiling constraints.
