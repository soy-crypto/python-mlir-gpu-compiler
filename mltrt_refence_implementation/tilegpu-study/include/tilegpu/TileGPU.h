#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "tilegpu/TileGPUOpsDialect.h.inc"

#define GET_OP_CLASSES
#include "tilegpu/TileGPUOps.h.inc"
