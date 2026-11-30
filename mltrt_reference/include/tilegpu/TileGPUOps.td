include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def TileGPU_Dialect : Dialect {
  let name = "tilegpu";
  let cppNamespace = "::mlir::tilegpu";
}

def TileGPU_GemmOp : Op<TileGPU_Dialect, "gemm"> {
  let summary = "overwrite C with A * B and an optional column bias and ReLU";
  let description = [{
    A, B, and C are static rank-two f32 matrices. C must not overlap any
    input storage. With bias_relu, add bias[j] to each completed dot product
    and write maximumf(sum + bias[j], +0.0). The bias is a rank-one f32 memref.
    The GPU lowering requires square tiles dividing M, N, and K.
  }];
  let arguments = (ins
    Arg<F32MemRef, "left matrix", [MemRead]>:$lhs,
    Arg<F32MemRef, "right matrix", [MemRead]>:$rhs,
    Arg<Optional<F32MemRef>, "column bias", [MemRead]>:$bias,
    Arg<F32MemRef, "output matrix", [MemWrite]>:$output,
    DenseI64ArrayAttr:$tile,
    StrAttr:$epilogue
  );
  let results = (outs);
  let hasVerifier = 1;
}

def TileGPU_ReluOp : Op<TileGPU_Dialect, "relu"> {
  let summary = "write max(input, 0) elementwise into output";
  let arguments = (ins
    Arg<F32MemRef, "input", [MemRead]>:$input,
    Arg<F32MemRef, "output", [MemWrite]>:$output,
    DenseI64ArrayAttr:$tile
  );
  let results = (outs);
}

def TileGPU_AddOp : Op<TileGPU_Dialect, "add"> {
  let summary = "add two f32 scalars";
  let arguments = (ins F32:$lhs, F32:$rhs);
  let results = (outs F32:$sum);
}
