"""Emit the 16×32 by 32×8 GEMM in TileGPU or StableHLO form."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/gputoy"))

from gputoy import Tensor, emit_stablehlo
from gputoy.codegen import emit_ir


def build_matmul():
    a = Tensor("a", (16, 32))
    b = Tensor("b", (32, 8))
    return a @ b


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ir", choices=["tilegpu", "stablehlo"], default="tilegpu")
    args = parser.parse_args()
    result = build_matmul()
    if args.ir == "stablehlo":
        print(emit_stablehlo(result), end="")
    else:
        print(emit_ir(result, tile_size=8))
