#include "tilegpu/TileGPU.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/Casting.h"

#include "tilegpu/TileGPUOpsDialect.cpp.inc"
#define GET_OP_CLASSES
#include "tilegpu/TileGPUOps.cpp.inc"

namespace mlir::tilegpu {

void TileGPUDialect::initialize() { addOperations<GemmOp, ReluOp, AddOp>(); }

LogicalResult GemmOp::verify() {
  auto lhs = cast<MemRefType>(getLhs().getType());
  auto rhs = cast<MemRefType>(getRhs().getType());
  auto output = cast<MemRefType>(getOutput().getType());
  if (lhs.getRank() != 2 || rhs.getRank() != 2 || output.getRank() != 2)
    return emitOpError("requires A, B, and C to be rank-2 matrices");
  if (!lhs.hasStaticShape() || !rhs.hasStaticShape() || !output.hasStaticShape())
    return emitOpError("requires statically known matrix dimensions");

  int64_t m = lhs.getDimSize(0), k = lhs.getDimSize(1), n = rhs.getDimSize(1);
  if (k != rhs.getDimSize(0))
    return emitOpError("requires A columns to equal B rows");
  if (m != output.getDimSize(0) || n != output.getDimSize(1))
    return emitOpError("requires C to have A's rows and B's columns");
  if (m == 0 || n == 0)
    return emitOpError("requires nonempty output dimensions for the GPU launch");

  // Threads load complete square tiles; the kernel has no masked tail.
  ArrayRef<int64_t> tile = getTileAttr().asArrayRef();
  if (tile.size() != 2 || tile[0] != tile[1] || tile[0] < 1 || tile[0] > 32)
    return emitOpError("requires a square tile with side length between 1 and 32");
  if (m % tile[0] || n % tile[0] || k % tile[0])
    return emitOpError("requires the tile size to divide M, K, and N");

  if (getOutput() == getLhs() || getOutput() == getRhs() ||
      getOutput() == getBias())
    return emitOpError("requires a separate output buffer");

  if (getEpilogue() == "none") {
    if (getBias())
      return emitOpError("plain GEMM expects only A, B, and C");
    return success();
  }
  if (getEpilogue() != "bias_relu")
    return emitOpError("unknown epilogue; expected none or bias_relu");
  if (!getBias())
    return emitOpError("bias_relu requires a bias operand");
  auto bias = cast<MemRefType>(getBias().getType());
  if (bias.getRank() != 1 || bias.getDimSize(0) != n)
    return emitOpError("bias_relu requires a static column bias of length N");
  return success();
}

} // namespace mlir::tilegpu
