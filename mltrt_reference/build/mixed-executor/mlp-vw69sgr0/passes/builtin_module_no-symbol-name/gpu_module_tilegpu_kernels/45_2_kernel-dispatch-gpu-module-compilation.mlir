// -----// IR Dump After DispatchGPUModuleCompilationPass (kernel-dispatch-gpu-module-compilation) //----- //
gpu.module @tilegpu_kernels [#nvvm.target<chip = "sm_86", flags = {spec = #dlti.target_device_spec<"maxSharedMemoryPerBlockKb" = 48 : i64, "maxRegisterPerBlock" = 65536 : i64>}>] attributes {kernel.gpu_module_kind = #kernel.gpu_module_kind.default} {
  func.func @tiled_gemm(%arg0: memref<8x16xf32>, %arg1: memref<16x32xf32>, %arg2: memref<8x32xf32>) attributes {gpu.kernel} {
    %cst = arith.constant 0.000000e+00 : f32
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %block_id_x = gpu.block_id  x
    %block_id_y = gpu.block_id  y
    %thread_id_x = gpu.thread_id  x
    %thread_id_y = gpu.thread_id  y
    %alloc = memref.alloc() : memref<8x8xf32, #gpu.address_space<workgroup>>
    %alloc_0 = memref.alloc() : memref<8x8xf32, #gpu.address_space<workgroup>>
    %0 = arith.muli %block_id_y, %c8 : index
    %1 = arith.muli %block_id_x, %c8 : index
    %2 = arith.addi %0, %thread_id_y : index
    %3 = arith.addi %1, %thread_id_x : index
    %4 = scf.for %arg3 = %c0 to %c16 step %c8 iter_args(%arg4 = %cst) -> (f32) {
      %5 = arith.addi %arg3, %thread_id_x : index
      %6 = arith.addi %arg3, %thread_id_y : index
      %7 = memref.load %arg0[%2, %5] : memref<8x16xf32>
      %8 = memref.load %arg1[%6, %3] : memref<16x32xf32>
      memref.store %7, %alloc[%thread_id_y, %thread_id_x] : memref<8x8xf32, #gpu.address_space<workgroup>>
      memref.store %8, %alloc_0[%thread_id_y, %thread_id_x] : memref<8x8xf32, #gpu.address_space<workgroup>>
      gpu.barrier
      %9 = scf.for %arg5 = %c0 to %c8 step %c1 iter_args(%arg6 = %arg4) -> (f32) {
        %10 = memref.load %alloc[%thread_id_y, %arg5] : memref<8x8xf32, #gpu.address_space<workgroup>>
        %11 = memref.load %alloc_0[%arg5, %thread_id_x] : memref<8x8xf32, #gpu.address_space<workgroup>>
        %12 = arith.mulf %10, %11 : f32
        %13 = arith.addf %12, %arg6 : f32
        scf.yield %13 : f32
      }
      gpu.barrier
      scf.yield %9 : f32
    }
    memref.store %4, %arg2[%2, %3] : memref<8x32xf32>
    return
  }
}

