cmake_minimum_required(VERSION 3.20)
project(TileGPU LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)

include_directories(${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
include_directories("${PROJECT_SOURCE_DIR}/include" "${PROJECT_BINARY_DIR}/include")

add_subdirectory(include/tilegpu)
add_library(TileGPU STATIC
  lib/TileGPU.cpp
  lib/LinalgToTileGPU.cpp
  lib/TileGPUToGPU.cpp
)
add_dependencies(TileGPU MLIRTileGPUOpsIncGen)
target_link_libraries(TileGPU PUBLIC
  MLIRIR MLIRBytecodeOpInterface MLIRSideEffectInterfaces MLIRPass
  MLIRArithDialect MLIRFuncDialect MLIRGPUDialect MLIRLinalgDialect
  MLIRMemRefDialect MLIRSCFDialect
)
add_executable(tilegpu-opt tools/tilegpu-opt.cpp)
target_link_libraries(tilegpu-opt PRIVATE TileGPU MLIROptLib)

llvm_update_compile_flags(TileGPU)
llvm_update_compile_flags(tilegpu-opt)
