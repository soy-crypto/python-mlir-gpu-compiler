# TileGPU study compiler

[Run the MLIR-TensorRT examples](docs/mlir-tensorrt.md) for the StableHLO frontend, TensorRT compiler path and upstream Executor. The original teaching backend below uses its own manifest and Python runtime. Both paths start with the same small Python graph.

- `a @ b` teaches GEMM verification, shared-memory tiling and cuBLAS dispatch.
- `relu(a @ b + bias)` teaches fusion, TensorRT engine building and execution across two backends.
- [The two-layer MLP](examples/mlp.py) passes a hidden activation from one layer to the next.

The inputs are static float32 tensors. A matrix product of shape `(M, K) @ (K, N)` has shape `(M, N)`. A column bias has shape `(N,)`. Each backend writes a fresh output.

## First run

From this directory, use Python 3.10 or newer:

```bash
python3 examples/matmul.py
python3 demo/inspect_compiler.py
```

The first command prints a rectangular GEMM in MLIR. The second prints the unfused MLIR and an execution plan. In that plan the TensorRT engine produces `v4`, the matrix with bias added. The TileGPU ReLU reads `v4` and writes `v5`. These commands work on a CPU. They show what the compiler intends to run.

## Try the two-layer MLP

Run `python3 examples/mlp.py` to inspect both execution plans on a CPU. Layer 1 transforms 16 input features into 32 hidden features. Layer 2 transforms those into 8 outputs. Both layers add a column bias. Only the hidden layer applies ReLU, so the model can return negative values.

On a configured GPU host, `python3 demo/verify_reference.py --only mlp` checks both implementations against the same NumPy result. The study backend fuses the hidden layer and emits separate final GEMM and bias kernels. TensorRT can group all five graph operations into one engine. See the [setup and rebuild guide](docs/rebuild.md).

## The six milestones

| Step | Where to look | How to check your rebuild |
|---|---|---|
| 1. Verify the frontend | [Python ops](python/gputoy/gputoy/language.py), [IR emission](python/gputoy/gputoy/codegen.py), [GEMM verifier](lib/TileGPU.cpp) | Parse both expressions with registered dialects. Reject mismatched K and an invalid tile. |
| 2. Lower GEMM to the GPU | [GEMM operation](include/tilegpu/TileGPUOps.td), [GPU lowering](lib/TileGPUToGPU.cpp) | On 64×64 inputs, check 64 blocks of 64 threads for tile 8 and 16 blocks of 256 threads for tile 16. Check both results against NumPy. |
| 3. Fuse the epilogue | [Linalg fusion pass](lib/LinalgToTileGPU.cpp) | Inspect one GPU launch for matmul, bias and ReLU. Check that another consumer of the raw product still gets the right value. |
| 4. Call cuBLAS | [Runtime](python/gputoy/gputoy/runtime.py), function `_sgemm` | Run `(32×48) @ (48×64)` with TileGPU and cuBLAS. Prefill the output with 5 to check overwrite semantics. |
| 5. Build an engine | [Partitioning](python/gputoy/gputoy/planner.py), [TensorRT backend](python/gputoy/gputoy/trt_backend.py) | Compile the three operations into one serialized engine. Compare the result with NumPy. |
| 6. Run a mixed program | [Package builder](python/gputoy/gputoy/compiler.py), [runtime](python/gputoy/gputoy/runtime.py) | Assign ReLU to TileGPU, then load the package in a fresh process. Check that the engine's output reaches ReLU. |

The Python planner groups operations before backend lowering. On the custom path the compiler uses MLIR passes to fuse Linalg and generate a GPU kernel. On the TensorRT path it translates the selected operations into a TensorRT network. This is a teaching implementation of the compiler/runtime split in MLIR-TensorRT with its own package format.

See [Rebuild it yourself](docs/rebuild.md) for exercises, setup, and commands for each milestone.
