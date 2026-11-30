"""Build a directory containing a static host plan and its native artifacts."""

import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .codegen import emit_ir, emit_linalg_ir
from .planner import make_plan


def _source_for_graph(result, steps, tile):
    # The original frontend has a direct TileGPU form for a single A @ B.
    # Other graphs stay in Linalg until a backend has been chosen.
    if result.op == "matmul" and len(steps) == 1 and steps[0]["backend"] == "tilegpu":
        lhs, rhs = result.inputs
        if lhs.op == rhs.op == "input" and lhs is not rhs:
            return emit_ir(result, tile_size=tile)
    return emit_linalg_ir(result)


def compile_program(result, directory, *, backend="auto", tile=8, fallback_ops=(),
                    sm="sm_86", llvm_dir=None, tilegpu_opt=None):
    """Compile a Python tensor graph. Return the newly published package path.

    'auto' prefers TensorRT. Exclude an operation name in fallback_ops to run
    its GPU fallback. LLVM_DIR names an LLVM build/install prefix, and
    TILEGPU_OPT names the TileGPU compiler executable.
    """
    plan = make_plan(result, backend=backend, tile=tile, fallback_ops=fallback_ops)
    destination = Path(directory).expanduser().absolute()
    if destination.exists():
        raise FileExistsError(f"Choose a new package directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    llvm_dir = llvm_dir or os.environ.get("LLVM_DIR")
    opt = tilegpu_opt or os.environ.get("TILEGPU_OPT") or shutil.which("tilegpu-opt")
    local_opt = Path(__file__).resolve().parents[3] / "build-reference" / "tilegpu-opt"
    if opt is None and local_opt.is_file():
        opt = local_opt
    source = _source_for_graph(result, plan["steps"], tile)

    # Publish the directory only after every engine and kernel has been built.
    with TemporaryDirectory(prefix=".gputoy-", dir=destination.parent) as tmp:
        staging = Path(tmp) / "package"
        staging.mkdir()
        source_file = staging / "source.mlir"
        source_file.write_text(source.rstrip() + "\n", encoding="utf-8")
        if opt is not None:
            subprocess.run([str(opt), str(source_file), "-o", os.devnull], check=True)

        for step in plan["steps"]:
            if step["backend"] == "tilegpu":
                from .native import build_kernel
                step["artifact"] = build_kernel(step, plan["shapes"], staging, tile=tile,
                                                sm=sm, llvm_dir=llvm_dir, tilegpu_opt=opt)
            elif step["backend"] == "tensorrt":
                from .trt_backend import build_engine
                step["artifact"] = build_engine(step, plan["shapes"], staging)
            # cuBLAS dispatch is fully described by the manifest and buffer shapes.
        (staging / "manifest.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
    return destination
