"""Select one tiled GEMM in StableHLO, compile it alongside TensorRT, and check @main."""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/gputoy"))
sys.path.insert(0, str(ROOT / "demo"))

from gputoy.codegen import emit_gemm
from gputoy.stablehlo import emit_stablehlo


def select_dot(ir, block, tile):
    """Return the first ordinary, statically tiled matrix multiply in program order."""
    if type(tile) is not int or not 1 <= tile <= 32:
        raise ValueError("tile must be an integer from 1 to 32")
    ordinary_dot = ir.Attribute.parse(
        "#stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>"
    )
    default_precision = ir.Attribute.parse(
        "[#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]"
    )
    for view in block.operations:
        op = view.operation
        if op.name != "stablehlo.dot_general":
            continue
        if op.attributes["dot_dimension_numbers"] != ordinary_dot:
            continue
        if "algorithm" in op.attributes:
            continue
        if ("precision_config" in op.attributes and
                op.attributes["precision_config"] != default_precision):
            continue
        values = (*op.operands, op.result)
        if not all(ir.RankedTensorType.isinstance(v.type) for v in values):
            continue
        types = [ir.RankedTensorType(v.type) for v in values]
        if any(t.rank != 2 or str(t.element_type) != "f32" or t.encoding is not None
               for t in types):
            continue
        (m, k), (k_rhs, n), result = [tuple(t.shape) for t in types]
        if (k != k_rhs or result != (m, n) or any(d <= 0 or d % tile for d in (m, k, n))
                or m // tile > 65535 or n // tile > 2**31 - 1):
            continue
        return op, (m, k, n)
    raise ValueError("no eligible static, aligned rank-two f32 dot_general in @main")


def make_scaffold(ir, name, types, dimensions, tile):
    a, b, c = types
    buffers = [ir.MemRefType.get(t.shape, t.element_type) for t in
               (ir.RankedTensorType(ty) for ty in types)]
    m, _, n = dimensions
    # The twelve implicit launch values precede the two workgroup buffers in
    # gpu.launch block-argument order. The wrapper below has an ordinary tensor
    # destination, so upstream's one-shot bufferization owns the boundary.
    ids = "\n".join(
        f"      %id{i} = gpu.{what} {axis}"
        for i, (what, axis) in enumerate((w, a) for w in
            ("block_id", "thread_id", "grid_dim", "block_dim") for a in "xyz")
    )
    shared = f"memref<{tile}x{tile}xf32, #gpu.address_space<workgroup>>"
    return ir.Module.parse(f"""
module {{
  gpu.module @{name} attributes {{kernel.gpu_module_kind = #kernel.gpu_module_kind.default}} {{
    func.func @tiled_gemm(%a: {buffers[0]}, %b: {buffers[1]}, %dest: {buffers[2]}) {{
{ids}
      %a_tile = memref.alloc() : {shared}
      %b_tile = memref.alloc() : {shared}
      return
    }}
  }}
  func.func private @template(%a: {a}, %b: {b}) -> {c} {{
    %gx = arith.constant {n // tile} : index
    %gy = arith.constant {m // tile} : index
    %side = arith.constant {tile} : index
    %one = arith.constant 1 : index
    %dest = tensor.empty() : {c}
    %result = kernel.call @{name}::@tiled_gemm grid[%gx, %gy, %one]
      block[%side, %side, %one] (%a, %b) outs(%dest) : ({a}, {b}, {c}) -> {c}
    return %result : {c}
  }}
}}""")


def fill_kernel(ir, scaffold, gpu_source):
    native = ir.Module.parse(gpu_source)
    source = native.body.operations[0].regions[0].blocks[0]
    launch, = (op for op in source.operations if op.operation.name == "gpu.launch")
    body = launch.regions[0].blocks[0]
    gpu_module, template = scaffold.body.operations
    kernel, = (op for op in gpu_module.regions[0].blocks[0].operations
               if op.operation.name == "func.func")
    dest = kernel.regions[0].blocks[0]
    scaffold_ops = [v.operation for v in dest.operations]
    ret = scaffold_ops[-1]
    if len(body.arguments) != 14 or len(scaffold_ops) != 15:
        raise ValueError("unexpected tilegpu.gemm launch dimensions or workgroup buffers")
    call, = (op for op in template.regions[0].blocks[0].operations
             if op.operation.name == "kernel.call")
    def launch_sizes(operands):
        return tuple(ir.IntegerAttr(v.owner.attributes["value"]).value for v in operands)
    if len(launch.operands) != 6 or launch_sizes(launch.operands) != launch_sizes(list(call.operands)[:6]):
        raise ValueError("native launch grid/block sizes differ from kernel.call")
    if len(source.arguments) != 3 or len(dest.arguments) != 3:
        raise ValueError("expected two input memrefs and one output memref")
    stores = [v for v in body.operations if v.operation.name == "memref.store"
              and v.operands[1] == source.arguments[2]]
    if len(stores) != 1:
        raise ValueError("expected one unconditional store to the native GEMM output per thread")
    # The device callee already uses memrefs. Upstream kernel.call permits a
    # tensor caller and bufferizes its inputs/outs to match these argument types.
    # Move the actual loop/loads/stores/barriers, including nested SSA regions.
    # Only replace captured launch IDs, workgroup allocations and host constants.
    replacements = list(zip(body.arguments, (op.result for op in scaffold_ops[:-1])))
    replacements.extend(zip(source.arguments, dest.arguments))
    target = ir.InsertionPoint(ret)
    for op in source.operations:
        if op.operation.name == "arith.constant":
            cloned = op.operation.clone(ip=target)
            replacements.append((op.result, cloned.result))
    for old, new in replacements:
        if old.type != new.type:
            raise ValueError(f"generated kernel ABI mismatch: {old.type} vs {new.type}")
    mapping = dict(replacements)

    def remap_captures(op):
        for i, operand in enumerate(op.operands):
            if operand in mapping:
                op.operands[i] = mapping[operand]
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    remap_captures(child.operation)

    for op in list(body.operations):
        if op.operation.name != "gpu.terminator":
            remap_captures(op.operation)
            op.operation.move_before(ret)
    scaffold.operation.verify()


def rewrite_first_gemm(source, folder, tilegpu_opt, tile=8):
    """Rewrite a real MLIR SSA operation and preserve all remaining producers and users."""
    try:
        from mlir_tensorrt.compiler import ir
    except (ImportError, OSError) as exc:
        raise RuntimeError("install the matching MLIR-TensorRT compiler Python bindings") from exc

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        main, = (v for v in module.body.operations if v.operation.name == "func.func"
                 and ir.StringAttr(v.attributes["sym_name"]).value == "main")
        block, = main.regions[0].blocks
        dot, dims = select_dot(ir, block, tile)
        (folder / "selected-dot.mlir").write_text(str(dot) + "\n")
        tile_source = folder / "selected.tilegpu.mlir"
        tile_source.write_text(emit_gemm(*dims, tile) + "\n")
        native_gpu = folder / "selected.gpu.mlir"
        subprocess.run([str(tilegpu_opt), str(tile_source), "--tilegpu-to-gpu",
                        "-o", str(native_gpu)], check=True)
        symbol = "tilegpu_kernels"
        used = {ir.StringAttr(v.attributes["sym_name"]).value for v in module.body.operations
                if "sym_name" in v.attributes}
        while symbol in used:
            symbol += "_"
        scaffold = make_scaffold(ir, symbol, [v.type for v in (*dot.operands, dot.result)], dims, tile)
        fill_kernel(ir, scaffold, native_gpu.read_text())
        gpu_module, template = scaffold.body.operations
        gpu_module.operation.clone(ip=ir.InsertionPoint.at_block_begin(module.body))
        wrapper = template.regions[0].blocks[0]
        mapping = dict(zip(wrapper.arguments, dot.operands))
        target = ir.InsertionPoint(dot)
        for view in wrapper.operations:
            op = view.operation
            if op.name == "func.return":
                dot.result.replace_all_uses_with(mapping[op.operands[0]])
                break
            new = op.clone(ip=target)
            for i, value in enumerate(op.operands):
                new.operands[i] = mapping[value]
            mapping.update(zip(op.results, new.results))
        dot.erase()
        module.operation.verify()
        return str(module)


def find_mixed_ir(dumps):
    for path in sorted(dumps.rglob("*.mlir")):
        data = path.read_text(encoding="utf-8", errors="replace")
        if (len(re.findall(r"(?m)^\s*cuda\.launch\s", data)) == 1
                and len(re.findall(r"(?m)^\s*(?:%[^=\n]+?=\s*)?trtrt\.enqueue(?:_alloc)?\s", data)) == 1
                and 'cuda.get_function "tiled_gemm"' in data):
            return path
    raise RuntimeError(f"expected one TensorRT enqueue and one TileGPU CUDA launch in {dumps}")


def main():
    import numpy as np
    from gputoy.mtrt import compile_stablehlo, run_executable
    from verify_mtrt import make_fixture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tilegpu-opt", default=os.environ.get("TILEGPU_OPT", "tilegpu-opt"))
    parser.add_argument("--compiler", help="mlir-tensorrt-compiler with kernel and TensorRT extensions")
    parser.add_argument("--output", type=Path, default=ROOT / "build/mixed-executor")
    parser.add_argument("--tile", type=int, default=8)
    parser.add_argument("--rewrite-only", action="store_true", help="stop after verifying mixed tensor IR")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="mlp-", dir=args.output)).resolve()
    graph, inputs, expected = make_fixture("mlp")
    source = emit_stablehlo(graph)
    (folder / "input.stablehlo.mlir").write_text(source)
    path = folder / "mixed.mlir"
    path.write_text(rewrite_first_gemm(source, folder, args.tilegpu_opt, args.tile) + "\n")
    print(f"Mixed tensor program: {path}", flush=True)
    if args.rewrite_only:
        return
    binary = folder / "mixed.rtexe"
    dumps = folder / "passes"
    compile_stablehlo(path, binary, compiler=args.compiler, dump_dir=dumps)
    shutil.copyfile(find_mixed_ir(dumps), folder / "mixed-host.mlir")
    actual = run_executable(binary, *inputs)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"expected {expected.shape} {expected.dtype}, got {actual.shape} {actual.dtype}")
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    print(f"PASS: one TileGPU launch and one TensorRT enqueue, {actual.size} outputs matched NumPy.")
    print(binary)


if __name__ == "__main__":
    main()
