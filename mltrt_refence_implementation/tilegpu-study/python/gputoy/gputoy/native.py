"""Compile TileGPU and elementwise GPU kernels to Linux MLIR CUDA wrappers."""

import ctypes as ct
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .codegen import emit_ir
from .language import Tensor, add_bias, matmul, relu


def _layout(step):
    """Return native arguments in operand order, including repeated inputs."""
    ops = step["ops"]
    kinds = tuple(op["op"] for op in ops)
    if kinds == ("matmul", "add_bias", "relu"):
        if (ops[1]["inputs"][0] != ops[0]["output"]
                or ops[2]["inputs"] != [ops[1]["output"]]):
            raise ValueError("expected a connected matmul -> add_bias -> relu chain")
        operands = [*ops[0]["inputs"], ops[1]["inputs"][1]]
    elif kinds in (("matmul",), ("relu",), ("add_bias",)):
        operands = list(ops[0]["inputs"])
    else:
        raise ValueError(f"unsupported native kernel: {kinds}")
    if step["outputs"] != [ops[-1]["output"]]:
        raise ValueError("a native kernel must have exactly its final result as output")
    return kinds, [*operands, ops[-1]["output"]]


def _elementwise_ir(kind, output_shape):
    # Our runtime guarantees contiguous row-major buffers. A flat memref is
    # sufficient for any rank of ReLU; column bias broadcasts at i % N.
    count = math.prod(output_shape)
    flat = f"memref<{count}xf32>"
    width = 128
    args = [f"%x: {flat}"]
    if kind == "add_bias":
        columns = output_shape[-1]
        bias_ty = f"memref<{columns}xf32>"
        args.append(f"%bias: {bias_ty}")
        compute = f"""%columns = arith.constant {columns} : index
      %col = arith.remui %i, %columns : index
      %b = memref.load %bias[%col] : {bias_ty}
      %result = arith.addf %v, %b : f32"""
    else:
        compute = """%zero = arith.constant 0.0 : f32
      %result = arith.maximumf %v, %zero : f32"""
    args.append(f"%out: {flat}")
    return f"""func.func @gputoy_entry({', '.join(args)}) {{
  %count = arith.constant {count} : index
  %blocks = arith.constant {(count + width - 1) // width} : index
  %width = arith.constant {width} : index
  %one = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %blocks, %gy = %one, %gz = %one)
             threads(%tx, %ty, %tz) in (%sx = %width, %sy = %one, %sz = %one) {{
    %base = arith.muli %bx, %sx : index
    %i = arith.addi %base, %tx : index
    %inside = arith.cmpi ult, %i, %count : index
    scf.if %inside {{
      %v = memref.load %x[%i] : {flat}
      {compute}
      memref.store %result, %out[%i] : {flat}
    }}
    gpu.terminator
  }}
  return
}}
"""


def kernel_source(step, shapes, tile):
    """Return input MLIR and the optional TileGPU pass pipeline."""
    kinds, ids = _layout(step)
    args = [Tensor(f"input{i}", shapes[name]) for i, name in enumerate(ids[:-1])]
    if kinds[0] == "matmul":
        value = matmul(*args[:2])
        m, k = args[0].shape
        n = args[1].shape[1]
        if type(tile) is not int or not 1 <= tile <= 32 or any(d % tile for d in (m, k, n)):
            raise ValueError(f"tile must be in [1, 32] and divide M={m}, K={k}, N={n}")
        if len(kinds) == 3:
            value = relu(add_bias(value, args[2]))
            source = emit_ir(value).replace("@forward(", "@gputoy_entry(", 1)
            passes = f"linalg-to-tilegpu{{tile-size={tile}}},tilegpu-to-gpu"
        else:
            source = emit_ir(value, tile_size=tile).replace("@gemm(", "@gputoy_entry(", 1)
            passes = "tilegpu-to-gpu"
        pipeline = f"builtin.module({passes})"
    else:
        value = add_bias(*args) if kinds == ("add_bias",) else relu(*args)
        source = _elementwise_ir(kinds[0], value.shape)
        pipeline = None
    if tuple(shapes[ids[-1]]) != value.shape:
        raise ValueError("native result shape does not match its output buffer")
    return source, pipeline


def build_kernel(step, shapes, directory, *, tile, sm, llvm_dir, tilegpu_opt):
    """Build one native step and retain its pre/post-lowering MLIR for inspection."""
    name = str(step["id"])
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"invalid kernel identifier: {name!r}")
    sm = str(sm).removeprefix("sm_")
    if not re.fullmatch(r"[0-9]{2,3}[af]?", sm):
        raise ValueError(f"expected an NVIDIA SM architecture, got {sm!r}")
    if not llvm_dir:
        raise ValueError("native compilation needs llvm_dir pointing to the LLVM build or install")
    llvm = Path(llvm_dir).expanduser().resolve()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source, pipeline = kernel_source(step, shapes, tile)
    prefix = directory / name
    original = prefix.with_suffix(".mlir")
    lowered = prefix.with_suffix(".gpu.mlir")
    original.write_text(source + "\n")
    if pipeline:
        if not tilegpu_opt:
            raise ValueError("GEMM needs the path to a built tilegpu-opt")
        subprocess.run([str(tilegpu_opt), f"--pass-pipeline={pipeline}", original, "-o", lowered],
                       check=True)
        if "gpu.launch" not in lowered.read_text():
            raise RuntimeError(f"TileGPU lowering produced no GPU launch; inspect {lowered}")
    else:
        lowered.write_text(source + "\n")

    # The host library embeds the CUDA kernel and launches it through
    # libmlir_cuda_runtime. The package runner calls its gputoy_entry symbol.
    target = f"--gpu-lower-to-nvvm-pipeline=cubin-chip=sm_{sm}"
    if sm in ("80", "86"):
        target += " cubin-features=+ptx71"
    libdir = llvm / "lib"
    with TemporaryDirectory(dir=directory) as tmp:
        tmp = Path(tmp)
        nvvm, ir, obj, so = (tmp / f"kernel.{ext}" for ext in ("mlir", "ll", "o", "so"))
        subprocess.run([llvm / "bin/mlir-opt", target, lowered, "-o", nvvm], check=True)
        subprocess.run([llvm / "bin/mlir-translate", "--mlir-to-llvmir", nvvm, "-o", ir], check=True)
        subprocess.run([llvm / "bin/llc", "-filetype=obj", "-relocation-model=pic",
                        ir, "-o", obj], check=True)
        subprocess.run([os.environ.get("CC", "cc"), "-shared", obj, f"-L{libdir}",
                        f"-Wl,-rpath,{libdir}", "-Wl,-z,defs", "-lmlir_cuda_runtime",
                        "-o", so], check=True)
        output = prefix.with_suffix(".so")
        os.replace(so, output)
    return output.name


def _memref_args(array, shape):
    # LLVM's expanded ranked memref ABI: allocated/aligned pointers, offset,
    # sizes, then strides measured in elements. Input may have a byte offset
    # in a CuPy allocation: data.ptr is already the view's first element.
    pointer = ct.c_void_p(array.data.ptr)
    stride = 1
    strides = []
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    indices = (0, *shape, *reversed(strides))
    return [pointer, pointer, *(ct.c_int64(i) for i in indices)]


def run_kernel(step, shapes, artifact_path, buffers, stream):
    """Launch a packaged native kernel on logical GPU 0."""
    import cupy as cp

    if cp.cuda.runtime.getDevice() != 0:
        raise ValueError("select logical CUDA device 0 for MLIR's CUDA runtime")
    kinds, ids = _layout(step)
    arguments = []
    for name in ids:
        array = buffers[name]
        shape = tuple(shapes[name])
        if (array.device.id != 0 or array.dtype.name != "float32" or array.shape != shape
                or not array.flags.c_contiguous):
            raise ValueError(f"{name} must be contiguous float32 on GPU 0 with shape {shape}")
        abi_shape = (math.prod(shape),) if kinds[0] in ("relu", "add_bias") else shape
        arguments.extend(_memref_args(array, abi_shape))
    entry = ct.CDLL(str(Path(artifact_path).resolve())).gputoy_entry
    entry.argtypes = [type(arg) for arg in arguments]
    entry.restype = None
    # MLIR's synchronous gpu.launch builds its own stream, so complete work
    # submitted by TensorRT/cuBLAS before it reads those same device buffers.
    stream.synchronize()
    entry(*arguments)
    cp.cuda.runtime.deviceSynchronize()
