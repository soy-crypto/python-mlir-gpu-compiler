// Fuse the precise buffer operations emitted by gputoy's Python frontend.
// A different access map, scalar computation or observable use keeps the
// original Linalg code intact.
#include "tilegpu/Passes.h"
#include "tilegpu/TileGPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"

namespace mlir::tilegpu {
namespace {

// gputoy places fresh intermediate allocations between consecutive consumers.
// Skip only these allocations; moving across a call or store could change a read.
Operation *nextComputation(Operation *op) {
  Operation *next = op->getNextNode();
  while (next && isa<memref::AllocOp>(next))
    next = next->getNextNode();
  return next;
}

bool isStandardMatmul(linalg::MatmulOp matmul) {
  auto *ctx = matmul.getContext();
  AffineExpr m = getAffineDimExpr(0, ctx), n = getAffineDimExpr(1, ctx);
  AffineExpr k = getAffineDimExpr(2, ctx);
  SmallVector<AffineMap> expected{
      AffineMap::get(3, 0, {m, k}, ctx), AffineMap::get(3, 0, {k, n}, ctx),
      AffineMap::get(3, 0, {m, n}, ctx)};
  if (!llvm::equal(matmul.getIndexingMapsArray(), expected))
    return false;
  // Generic assembly can supply an explicit scalar body even for a named op.
  Block &body = matmul->getRegion(0).front();
  if (body.getNumArguments() != 3 || body.getOperations().size() != 3)
    return false;
  auto mul = dyn_cast<arith::MulFOp>(body.front());
  auto add = dyn_cast<arith::AddFOp>(body.front().getNextNode());
  auto yield = dyn_cast<linalg::YieldOp>(body.back());
  if (!mul || !add || !yield || yield->getNumOperands() != 1)
    return false;
  Value accumulator = body.getArgument(2);
  bool addsProduct = (add.getLhs() == accumulator && add.getRhs() == mul.getResult()) ||
                     (add.getRhs() == accumulator && add.getLhs() == mul.getResult());
  return addsProduct && mul.getLhs() == body.getArgument(0) &&
         mul.getRhs() == body.getArgument(1) && yield->getOperand(0) == add.getResult();
}

bool hasParallelMaps(linalg::GenericOp op, ArrayRef<AffineMap> expected) {
  return op.getNumLoops() == 2 && op.getNumParallelLoops() == 2 &&
         llvm::equal(op.getIndexingMapsArray(), expected);
}

// Check the yielded computation, including operand order, rather than merely
// finding an add or max somewhere inside a generic operation with side effects.
template <typename BinaryOp>
BinaryOp soleYieldedOp(linalg::GenericOp op) {
  Block &body = op->getRegion(0).front();
  if (body.getOperations().size() != 2)
    return {};
  auto binary = dyn_cast<BinaryOp>(body.front());
  auto yield = dyn_cast<linalg::YieldOp>(body.back());
  if (!binary || !yield || yield->getNumOperands() != 1 ||
      yield->getOperand(0) != binary.getResult())
    return {};
  return binary;
}

bool isColumnBias(linalg::GenericOp op, Value product) {
  if (!op || op->getNumResults() || op->getNumOperands() != 3 || op->getOperand(0) != product)
    return false;
  auto *ctx = op.getContext();
  auto identity = AffineMap::getMultiDimIdentityMap(2, ctx);
  auto column = AffineMap::get(2, 0, {getAffineDimExpr(1, ctx)}, ctx);
  if (!hasParallelMaps(op, {identity, column, identity}))
    return false;
  Block &body = op->getRegion(0).front();
  auto add = soleYieldedOp<arith::AddFOp>(op);
  return add && add.getLhs() == body.getArgument(0) &&
         add.getRhs() == body.getArgument(1);
}

bool isRelu(linalg::GenericOp op, Value sum) {
  if (!op || op->getNumResults() || op->getNumOperands() != 2 || op->getOperand(0) != sum)
    return false;
  auto identity = AffineMap::getMultiDimIdentityMap(2, op.getContext());
  if (!hasParallelMaps(op, {identity, identity}))
    return false;
  auto maximum = soleYieldedOp<arith::MaximumFOp>(op);
  return maximum && maximum.getLhs() == op->getRegion(0).front().getArgument(0) &&
         matchPattern(maximum.getRhs(), m_PosZeroFloat());
}

// A temporary is removable only if the matched operations have exclusive
// access to it from allocation to its single deallocation after the chain.
memref::DeallocOp privateTemporaryEnd(Value buffer, Operation *last,
                                      ArrayRef<Operation *> allowedUsers) {
  if (!buffer.getDefiningOp<memref::AllocOp>())
    return {};
  memref::DeallocOp end;
  for (Operation *user : buffer.getUsers()) {
    if (llvm::is_contained(allowedUsers, user))
      continue;
    auto dealloc = dyn_cast<memref::DeallocOp>(user);
    if (!dealloc || end || user->getBlock() != last->getBlock() ||
        !last->isBeforeInBlock(user))
      return {};
    end = dealloc;
  }
  return end;
}

bool isSeparateOutput(Value output, ValueRange inputs, func::FuncOp function) {
  // Limit the proof to fresh allocations and bare entry arguments. In
  // particular, a subview of the output could also be an input to the GEMM.
  auto isEntryArgument = [&](Value value) {
    auto arg = dyn_cast<BlockArgument>(value);
    return arg && arg.getOwner() == &function.getBody().front();
  };
  if (!llvm::all_of(inputs, [&](Value input) {
        return input != output &&
               (input.getDefiningOp<memref::AllocOp>() || isEntryArgument(input));
      }))
    return false;
  if (output.getDefiningOp<memref::AllocOp>())
    return true;
  if (!isEntryArgument(output))
    return false;
  unsigned number = cast<BlockArgument>(output).getArgNumber();
  return static_cast<bool>(function.getArgAttrOfType<UnitAttr>(number, "tilegpu.noalias"));
}

bool fitsTile(Value lhs, Value rhs, Value bias, Value output, int64_t tile) {
  auto isStaticF32 = [](Value value, int64_t rank) {
    auto type = dyn_cast<MemRefType>(value.getType());
    return type && type.getRank() == rank && type.hasStaticShape() &&
           type.getElementType().isF32() && type.getLayout().isIdentity();
  };
  if (!isStaticF32(lhs, 2) || !isStaticF32(rhs, 2) ||
      !isStaticF32(bias, 1) || !isStaticF32(output, 2))
    return false;
  auto a = cast<MemRefType>(lhs.getType()), b = cast<MemRefType>(rhs.getType());
  auto c = cast<MemRefType>(output.getType());
  int64_t m = a.getDimSize(0), k = a.getDimSize(1), n = b.getDimSize(1);
  return m > 0 && n > 0 && m % tile == 0 && k % tile == 0 && n % tile == 0 &&
         k == b.getDimSize(0) && c.getDimSize(0) == m && c.getDimSize(1) == n &&
         cast<MemRefType>(bias.getType()).getDimSize(0) == n;
}

bool initializesToZero(linalg::FillOp fill, Value product) {
  if (!fill || fill->getNumResults() || fill->getNumOperands() != 2 ||
      fill->getOperand(1) != product || !matchPattern(fill->getOperand(0), m_PosZeroFloat()))
    return false;
  Block &body = fill->getRegion(0).front();
  auto yield = dyn_cast<linalg::YieldOp>(body.back());
  return body.getNumArguments() == 2 && llvm::hasSingleElement(body) &&
         yield && yield->getNumOperands() == 1 && yield->getOperand(0) == body.getArgument(0);
}

void fuseIfLegal(linalg::MatmulOp matmul, int64_t tile) {
  auto fill = dyn_cast_or_null<linalg::FillOp>(matmul->getPrevNode());
  if (matmul->getNumOperands() != 3 || matmul->getNumResults() || !isStandardMatmul(matmul))
    return;
  Value lhs = matmul->getOperand(0), rhs = matmul->getOperand(1);
  Value product = matmul->getOperand(2);
  if (!initializesToZero(fill, product))
    return;

  auto add = dyn_cast_or_null<linalg::GenericOp>(nextComputation(matmul));
  if (!isColumnBias(add, product))
    return;
  Value bias = add->getOperand(1), sum = add->getOperand(2);
  auto relu = dyn_cast_or_null<linalg::GenericOp>(nextComputation(add));
  if (!isRelu(relu, sum))
    return;
  Value output = relu->getOperand(1);
  auto function = matmul->getParentOfType<func::FuncOp>();
  if (!function || product == sum || sum == output || product == output ||
      !fitsTile(lhs, rhs, bias, output, tile) ||
      !isSeparateOutput(output, ValueRange{lhs, rhs, bias}, function))
    return;

  auto freeProduct = privateTemporaryEnd(product, relu, {fill, matmul, add});
  auto freeSum = privateTemporaryEnd(sum, relu, {add, relu});
  if (!freeProduct || !freeSum)
    return;
  // No matched input may be one of the two allocations we are about to erase.
  for (Value input : {lhs, rhs, bias})
    if (input == product || input == sum)
      return;

  OpBuilder builder(relu);
  builder.create<GemmOp>(relu.getLoc(), lhs, rhs, bias, output,
                         builder.getDenseI64ArrayAttr({tile, tile}),
                         builder.getStringAttr("bias_relu"));
  auto allocProduct = product.getDefiningOp<memref::AllocOp>();
  auto allocSum = sum.getDefiningOp<memref::AllocOp>();
  freeProduct.erase();
  freeSum.erase();
  relu.erase();
  add.erase();
  matmul.erase();
  fill.erase();
  allocProduct.erase();
  allocSum.erase();
}

struct LinalgToTileGPUPass
    : PassWrapper<LinalgToTileGPUPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToTileGPUPass)
  LinalgToTileGPUPass() = default;
  LinalgToTileGPUPass(const LinalgToTileGPUPass &other) : PassWrapper(other) {}
  Option<int64_t> tileSize{*this, "tile-size", llvm::cl::desc("Square GPU tile side"),
                           llvm::cl::init(8)};
  StringRef getArgument() const final { return "linalg-to-tilegpu"; }
  StringRef getDescription() const final { return "Fuse a static GEMM, column bias and ReLU"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<TileGPUDialect>();
  }
  void runOnOperation() final {
    if (tileSize < 1 || tileSize > 32) {
      getOperation().emitError("tile-size must be between 1 and 32");
      signalPassFailure();
      return;
    }
    SmallVector<linalg::MatmulOp> candidates;
    getOperation().walk([&](linalg::MatmulOp op) { candidates.push_back(op); });
    for (linalg::MatmulOp op : candidates)
      fuseIfLegal(op, tileSize);
  }
};

} // namespace

void registerLinalgToTileGPUPass() { PassRegistration<LinalgToTileGPUPass>{}; }

} // namespace mlir::tilegpu
