// -----// IR Dump After KernelNormalizeQuantizedConversionsPass (kernel-normalize-quantized-conversions) //----- //
gpu.module @tilegpu_kernels [#nvvm.target<chip = "sm_86", flags = {spec = #dlti.target_device_spec<"maxSharedMemoryPerBlockKb" = 48 : i64, "maxRegisterPerBlock" = 65536 : i64>}>] attributes {kernel.gpu_module_kind = #kernel.gpu_module_kind.default} {
  memref.global "private" @__shared_memory___0 : memref<8x8xf32, #gpu.address_space<workgroup>> {alignment = 16 : i64}
  memref.global "private" @__shared_memory__ : memref<8x8xf32, #gpu.address_space<workgroup>> {alignment = 16 : i64}
  func.func @tiled_gemm(%arg0: memref<f32>, %arg1: memref<f32>, %arg2: memref<f32>) attributes {gpu.kernel} {
    %cst = arith.constant 0.000000e+00 : f32
    %c16 = arith.constant 16 : index
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %0 = memref.get_global @__shared_memory___0 : memref<8x8xf32, #gpu.address_space<workgroup>>
    %1 = memref.get_global @__shared_memory__ : memref<8x8xf32, #gpu.address_space<workgroup>>
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [0], sizes: [8, 32], strides: [32, 1] : memref<f32> to memref<8x32xf32>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg1 to offset: [0], sizes: [16, 32], strides: [32, 1] : memref<f32> to memref<16x32xf32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg0 to offset: [0], sizes: [8, 16], strides: [16, 1] : memref<f32> to memref<8x16xf32>
    %block_id_x = gpu.block_id  x
    %block_id_y = gpu.block_id  y
    %thread_id_x = gpu.thread_id  x
    %thread_id_y = gpu.thread_id  y
    %2 = arith.muli %block_id_y, %c8 : index
    %3 = arith.muli %block_id_x, %c8 : index
    %4 = arith.addi %2, %thread_id_y : index
    %5 = arith.addi %3, %thread_id_x : index
    %6 = scf.for %arg3 = %c0 to %c16 step %c8 iter_args(%arg4 = %cst) -> (f32) {
      %7 = arith.addi %arg3, %thread_id_x : index
      %8 = arith.addi %arg3, %thread_id_y : index
      %9 = memref.load %reinterpret_cast_1[%4, %7] : memref<8x16xf32>
      %10 = memref.load %reinterpret_cast_0[%8, %5] : memref<16x32xf32>
      memref.store %9, %0[%thread_id_y, %thread_id_x] : memref<8x8xf32, #gpu.address_space<workgroup>>
      memref.store %10, %1[%thread_id_y, %thread_id_x] : memref<8x8xf32, #gpu.address_space<workgroup>>
      gpu.barrier
      %11 = scf.for %arg5 = %c0 to %c8 step %c1 iter_args(%arg6 = %arg4) -> (f32) {
        %12 = memref.load %0[%thread_id_y, %arg5] : memref<8x8xf32, #gpu.address_space<workgroup>>
        %13 = memref.load %1[%arg5, %thread_id_x] : memref<8x8xf32, #gpu.address_space<workgroup>>
        %14 = arith.mulf %12, %13 : f32
        %15 = arith.addf %14, %arg6 : f32
        scf.yield %15 : f32
      }
      gpu.barrier
      scf.yield %11 : f32
    }
    memref.store %6, %reinterpret_cast[%4, %5] : memref<8x32xf32>
    return
  }
}

