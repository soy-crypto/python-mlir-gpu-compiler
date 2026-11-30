# Run the upstream MLIR-TensorRT path

Start with a matrix multiply that you already know: `A[16,32] @ B[32,8]`.
The Python graph emits StableHLO. NVIDIA's compiler groups eligible ops, lowers them into its TensorRT dialect, builds the engine, and packages the host program in an Executor `.rtexe`. The verification script reopens that file with NVIDIA's Python Executor runtime and checks the result against NumPy. The input graph contains no constant weight matrices, so the compiler must handle real runtime operands.

## Read and run on CPU

From the extracted project root:

```sh
python3 examples/matmul.py --ir stablehlo
python3 demo/verify_mtrt.py --model mlp --emit-only
PYTHONPATH=python/gputoy python3 -m unittest discover -s python/gputoy/test -p 'test_*.py' -v
```

The MLP computes `hidden = relu(x @ w1 + b1)` followed by `y = hidden @ w2 + b2`. A column bias of shape `[N]` broadcasts along dimension 1 of an `[M,N]` matrix. The output fixture contains both positive and negative values.

## Set up on an NVIDIA GPU

The integration targets NVIDIA/TensorRT-Incubator revision `e5b2b59572155f4259cf8bc8a9d220600f054949`. Use the tools and Python bindings from the same revision/build. The full build includes CUDA, the TensorRT extension, kernel generation, and the Executor runtime. Follow [NVIDIA's build instructions at this revision](https://github.com/NVIDIA/TensorRT-Incubator/blob/e5b2b59572155f4259cf8bc8a9d220600f054949/mlir-tensorrt/docs/Building.md). Use the Python interpreter for which the bindings were built.

For an existing source build, set `MTRT_BUILD` to its absolute build directory:

```sh
export PATH="$MTRT_BUILD/bin:$PATH"
export PYTHONPATH="$MTRT_BUILD/python_packages/mlir_tensorrt_compiler:$MTRT_BUILD/python_packages/mlir_tensorrt_runtime${PYTHONPATH:+:$PYTHONPATH}"
command -v mlir-tensorrt-compiler
python3 -c 'import mlir_tensorrt.compiler.ir; import mlir_tensorrt.runtime.api'
```

Use the build's documented shared-library search path for TensorRT and CUDA. The ordinary `tensorrt` Python package supplies the study backend's builder. The upstream examples use the separate `mlir_tensorrt` tools and bindings.

## Run a real engine

```sh
python3 demo/verify_mtrt.py --model matmul
python3 demo/verify_mtrt.py --model mlp
```

Each command creates a fresh subdirectory in `build/mtrt/`:

| Artifact | What to look for |
| --- | --- |
| `input.stablehlo.mlir` | Tensor arguments, dot products, bias broadcasts and activation when present |
| `passes/` | Actual IR printed by the compiler at intermediate stages |
| `tensorrt-stage.mlir` | A pass dump containing `tensorrt.matrix_multiply` |
| `model.rtexe` | The actual binary that the script opens and executes |

A run prints PASS only after the output shape, dtype, and values match the NumPy result. The matmul covers 128 values. The MLP covers 64 signed outputs. The scripts use small integer-valued float32 inputs so that both the input and reference are easy to reproduce.

## Where the code lives

| File | Responsibility |
| --- | --- |
| `python/gputoy/gputoy/stablehlo.py` | Emit a public `@main` with arguments in graph dependency order |
| `python/gputoy/gputoy/mtrt.py` | Invoke the upstream compiler, locate the TensorRT IR, load a saved executable and pass NumPy data to the Executor |
| `demo/verify_mtrt.py` | Construct the test graphs and check the actual model outputs |
| `python/gputoy/gputoy/planner.py`, `trt_backend.py`, `runtime.py` | The original teaching path using a Python graph planner, TensorRT builder, and JSON manifest |

For example, `tensorrt-stage.mlir` should show a matrix multiply consuming a `16×32` left input and a `32×8` right input. The engine that implements this operation can choose its own GPU kernels.

## Run one TensorRT engine and one TileGPU kernel in one executable

Build this archive's `tilegpu-opt` following [the native build steps](rebuild.md#build-the-native-compiler), and export `TILEGPU_OPT` as the absolute path to that binary. The upstream build must have both the TensorRT and kernel-generation extensions enabled. The two tools exchange textual MLIR. The GPU dialect syntax used by both builds must be compatible.

```sh
python3 integration/mixed_executor.py --rewrite-only
python3 integration/mixed_executor.py
```

The first command performs the MLIR rewrite and verifies the resulting module. The second runs the GPU acceptance test. The policy deliberately assigns the first eligible aligned, static rank-two `f32` matmul to TileGPU. The remaining ops, including the second matmul, are available for upstream TensorRT clustering. This is an explicit demonstration policy, since both matmuls are ordinarily eligible for TensorRT.

Read the artifacts in the printed run directory in this order:

1. `selected.tilegpu.mlir` and `selected.gpu.mlir` show the custom GEMM operation before and after the C++ pass.
2. `mixed.mlir` contains an upstream `kernel.call` and its GPU module. The module contains the workgroup tiles, barriers and reduction loops from that C++ pass.
3. `mixed-host.mlir` records the GPU launch and TensorRT enqueue in the host program. The first matmul produces a GPU intermediate consumed by the rest of the model.
4. `mixed.rtexe` is the upstream executable that the script runs and checks against NumPy. There is no Python numerical fallback in this test.

The custom selection rule and kernel adaptation live in `integration/mixed_executor.py`. NVIDIA's compiler handles the remaining clustering, bufferization, PTX generation, engine building and final packaging. The old `manifest.json` runner and direct TensorRT Python builder belong to the separate study path.

Source references for the pinned API: [kernel launch ABI](https://github.com/NVIDIA/TensorRT-Incubator/blob/e5b2b59572155f4259cf8bc8a9d220600f054949/mlir-tensorrt/compiler/test/IntegrationTests/CUDA/cuda-launch-kernel.mlir), [Executor runtime example](https://github.com/NVIDIA/TensorRT-Incubator/blob/e5b2b59572155f4259cf8bc8a9d220600f054949/mlir-tensorrt/compiler/test/python/IntegrationTests/test_stablehlo_add.py), and [compiler pipeline](https://github.com/NVIDIA/TensorRT-Incubator/blob/e5b2b59572155f4259cf8bc8a9d220600f054949/mlir-tensorrt/docs/StableHLOCompiler.md).
