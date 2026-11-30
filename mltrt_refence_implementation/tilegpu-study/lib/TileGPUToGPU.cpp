#include "tilegpu/Passes.h"
#include "tilegpu/TileGPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

namespace mlir::tilegpu {
namespace {

void lowerGemm(GemmOp gemm) {
  OpBuilder builder(gemm);
  Location loc = gemm.getLoc();
  Value lhs = gemm.getLhs(), rhs = gemm.getRhs(), output = gemm.getOutput();
  auto lhsType = cast<MemRefType>(lhs.getType());
  auto outputType = cast<MemRefType>(output.getType());
  int64_t side = gemm.getTileAttr().asArrayRef()[0];

  auto index = [&](int64_t n) -> Value {
    return builder.create<arith::ConstantIndexOp>(loc, n);
  };
  Value gridX = index(outputType.getDimSize(1) / side);
  Value gridY = index(outputType.getDimSize(0) / side);
  Value tileSize = index(side), one = index(1);
  auto shared = gpu::AddressSpaceAttr::get(builder.getContext(),
                                           gpu::AddressSpace::Workgroup);
  auto tileType = MemRefType::get({side, side}, builder.getF32Type(),
                                  MemRefLayoutAttrInterface{}, shared);
  auto launch = builder.create<gpu::LaunchOp>(loc, gridX, gridY, one,
                                              tileSize, tileSize, one);
  Value sharedA = launch.addWorkgroupAttribution(tileType, loc);
  Value sharedB = launch.addWorkgroupAttribution(tileType, loc);
  builder.setInsertionPointToStart(&launch.getBody().front());

  // A block owns one square of C. A thread owns C[row, col] throughout K.
  auto block = launch.getBlockIds();
  auto thread = launch.getThreadIds();
  Value firstRow = builder.create<arith::MulIOp>(loc, block.y, tileSize);
  Value firstCol = builder.create<arith::MulIOp>(loc, block.x, tileSize);
  Value row = builder.create<arith::AddIOp>(loc, firstRow, thread.y);
  Value col = builder.create<arith::AddIOp>(loc, firstCol, thread.x);
  Value start = index(0), end = index(lhsType.getDimSize(1));
  Value zero = builder.create<arith::ConstantOp>(loc, builder.getF32FloatAttr(0.0));

  auto tiles = builder.create<scf::ForOp>(loc, start, end, tileSize, ValueRange{zero});
  builder.setInsertionPointToStart(tiles.getBody());
  Value k = tiles.getInductionVar();
  Value aCol = builder.create<arith::AddIOp>(loc, k, thread.x);
  Value bRow = builder.create<arith::AddIOp>(loc, k, thread.y);
  Value a = builder.create<memref::LoadOp>(loc, lhs, ValueRange{row, aCol});
  Value b = builder.create<memref::LoadOp>(loc, rhs, ValueRange{bRow, col});
  builder.create<memref::StoreOp>(loc, a, sharedA, ValueRange{thread.y, thread.x});
  builder.create<memref::StoreOp>(loc, b, sharedB, ValueRange{thread.y, thread.x});
  // Other threads will read the elements this thread just loaded.
  builder.create<gpu::BarrierOp>(loc);

  auto dot = builder.create<scf::ForOp>(loc, start, tileSize, one,
                                        ValueRange{tiles.getRegionIterArgs()[0]});
  builder.setInsertionPointToStart(dot.getBody());
  Value i = dot.getInductionVar();
  Value aElement = builder.create<memref::LoadOp>(loc, sharedA, ValueRange{thread.y, i});
  Value bElement = builder.create<memref::LoadOp>(loc, sharedB, ValueRange{i, thread.x});
  Value product = builder.create<arith::MulFOp>(loc, aElement, bElement);
  Value sum = builder.create<arith::AddFOp>(loc, product, dot.getRegionIterArgs()[0]);
  builder.create<scf::YieldOp>(loc, sum);
  builder.setInsertionPointAfter(dot);
  // Finish all reads before reusing shared memory for the next K tile.
  builder.create<gpu::BarrierOp>(loc);
  builder.create<scf::YieldOp>(loc, dot.getResult(0));
  builder.setInsertionPointAfter(tiles);

  Value result = tiles.getResult(0);
  if (Value bias = gemm.getBias()) {
    Value offset = builder.create<memref::LoadOp>(loc, bias, ValueRange{col});
    result = builder.create<arith::AddFOp>(loc, result, offset);
    result = builder.create<arith::MaximumFOp>(loc, result, zero);
  }
  builder.create<memref::StoreOp>(loc, result, output, ValueRange{row, col});
  builder.create<gpu::TerminatorOp>(loc);
  gemm.erase();
}

struct TileGPUToGPUPass : PassWrapper<TileGPUToGPUPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TileGPUToGPUPass)

  StringRef getArgument() const final { return "tilegpu-to-gpu"; }
  void runOnOperation() final {
    getOperation().walk([](GemmOp op) { lowerGemm(op); });
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, gpu::GPUDialect, memref::MemRefDialect,
                    scf::SCFDialect>();
  }
};

} // namespace

void registerTileGPUToGPUPass() { PassRegistration<TileGPUToGPUPass>{}; }

} // namespace mlir::tilegpu
