module {
  func.func @gemm(%arg0: memref<8x16xf32>, %arg1: memref<16x32xf32>, %arg2: memref<8x32xf32>) {
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c1_0 = arith.constant 1 : index
    gpu.launch blocks(%arg3, %arg4, %arg5) in (%arg9 = %c4, %arg10 = %c1, %arg11 = %c1_0) threads(%arg6, %arg7, %arg8) in (%arg12 = %c8, %arg13 = %c8, %arg14 = %c1_0) workgroup(%arg15 : memref<8x8xf32, #gpu.address_space<workgroup>>, %arg16 : memref<8x8xf32, #gpu.address_space<workgroup>>) {
      %0 = arith.muli %arg4, %c8 : index
      %1 = arith.muli %arg3, %c8 : index
      %2 = arith.addi %0, %arg7 : index
      %3 = arith.addi %1, %arg6 : index
      %c0 = arith.constant 0 : index
      %c16 = arith.constant 16 : index
      %cst = arith.constant 0.000000e+00 : f32
      %4 = scf.for %arg17 = %c0 to %c16 step %c8 iter_args(%arg18 = %cst) -> (f32) {
        %5 = arith.addi %arg17, %arg6 : index
        %6 = arith.addi %arg17, %arg7 : index
        %7 = memref.load %arg0[%2, %5] : memref<8x16xf32>
        %8 = memref.load %arg1[%6, %3] : memref<16x32xf32>
        memref.store %7, %arg15[%arg7, %arg6] : memref<8x8xf32, #gpu.address_space<workgroup>>
        memref.store %8, %arg16[%arg7, %arg6] : memref<8x8xf32, #gpu.address_space<workgroup>>
        gpu.barrier
        %9 = scf.for %arg19 = %c0 to %c8 step %c1_0 iter_args(%arg20 = %arg18) -> (f32) {
          %10 = memref.load %arg15[%arg7, %arg19] : memref<8x8xf32, #gpu.address_space<workgroup>>
          %11 = memref.load %arg16[%arg19, %arg6] : memref<8x8xf32, #gpu.address_space<workgroup>>
          %12 = arith.mulf %10, %11 : f32
          %13 = arith.addf %12, %arg20 : f32
          scf.yield %13 : f32
        }
        gpu.barrier
        scf.yield %9 : f32
      }
      memref.store %4, %arg2[%2, %3] : memref<8x32xf32>
      gpu.terminator
    }
    return
  }
}

