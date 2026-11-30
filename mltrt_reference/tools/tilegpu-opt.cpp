#include "tilegpu/Passes.h"
#include "tilegpu/TileGPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                  mlir::linalg::LinalgDialect, mlir::memref::MemRefDialect,
                  mlir::tilegpu::TileGPUDialect>();
  mlir::tilegpu::registerLinalgToTileGPUPass();
  mlir::tilegpu::registerTileGPUToGPUPass();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "TileGPU optimizer", registry));
}
