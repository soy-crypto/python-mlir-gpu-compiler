"""The smallest TileGPU program: a (16×32) matrix multiplied by a (32×8) matrix."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/gputoy"))

from gputoy import Tensor
from gputoy.codegen import emit_ir


if __name__ == "__main__":
    a = Tensor("a", (16, 32))
    b = Tensor("b", (32, 8))
    print(emit_ir(a @ b, tile_size=8))
