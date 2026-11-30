"""Exercise the registered dialects and native passes. No GPU is required.

    python3 python/gputoy/test/check_native.py build/tilegpu-opt
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gputoy.codegen import emit_gemm, emit_ir
from gputoy.language import Tensor, matmul, relu


def run(opt, ir, pipeline="", *, diagnostic=None):
    args = [str(opt)]
    if pipeline:
        args.append(f"--pass-pipeline=builtin.module({pipeline})")
    proc = subprocess.run(args, input=ir, text=True, capture_output=True)
    if diagnostic is None:
        if proc.returncode:
            raise AssertionError(proc.stderr)
    elif proc.returncode == 0 or diagnostic not in proc.stderr:
        raise AssertionError(f"expected diagnostic {diagnostic!r}, got {proc.stderr}")
    return proc.stdout


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tilegpu_opt", type=Path)
    opt = cli.parse_args().tilegpu_opt.resolve()
    a, b, bias = Tensor("a", (16, 32)), Tensor("b", (32, 16)), Tensor("bias", (16,))
    plain = emit_gemm(16, 32, 16, 8)
    composite = emit_ir(relu(matmul(a, b) + bias))

    run(opt, plain)
    run(opt, composite)
    fused = run(opt, composite, "linalg-to-tilegpu{tile-size=16}")
    assert fused.count("tilegpu.gemm") == 1 and 'epilogue = "bias_relu"' in fused
    assert "16, 16" in fused and "linalg." not in fused and "memref.alloc" not in fused
    lowered = run(opt, composite, "linalg-to-tilegpu,tilegpu-to-gpu")
    assert lowered.count("gpu.launch ") == 1
    assert "arith.maximumf" in lowered and "tilegpu.gemm" not in lowered

    # These graphs must remain valid, unfused Linalg.
    extra_use = composite.replace("  memref.dealloc %tmp0", "  memref.copy %tmp0, %out : "
                                  "memref<16x16xf32> to memref<16x16xf32>\n  memref.dealloc %tmp0")
    # Deferring the reads of A until after this write would change the result.
    intervening_write = composite.replace("  linalg.generic {",
        "  linalg.fill ins(%zero : f32) outs(%arg0 : memref<16x32xf32>)\n  linalg.generic {", 1)
    for ir in (extra_use, intervening_write, composite.replace(" {tilegpu.noalias}", ""),
               composite.replace("arith.maximumf", "arith.minimumf"),
               composite.replace("-> (j)>", "-> (i)>"),
               composite.replace("constant 0.0", "constant 1.0")):
        kept = run(opt, ir, "linalg-to-tilegpu")
        assert "linalg.matmul" in kept and "tilegpu.gemm" not in kept

    run(opt, plain.replace("16x32xf32", "16x33xf32").replace("32x16xf32", "33x16xf32"),
        diagnostic="tile size to divide M, K, and N")
    run(opt, plain.replace("8, 8", "4, 8"), diagnostic="square tile")
    run(opt, plain.replace('"none"', '"bias_relu"'), diagnostic="requires a bias operand")
    run(opt, plain.replace('"none"', '"unknown"'), diagnostic="unknown epilogue")
    run(opt, fused.replace("memref<16xf32>", "memref<15xf32>"),
        diagnostic="static column bias of length N")
    print("PASS: native IR parsing, fusion legality, GPU launch and GEMM diagnostics")


if __name__ == "__main__":
    main()
