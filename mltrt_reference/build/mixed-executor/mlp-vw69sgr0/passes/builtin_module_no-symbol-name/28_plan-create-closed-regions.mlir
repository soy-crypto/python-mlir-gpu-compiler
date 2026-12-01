// -----// IR Dump After CreateClosedRegionsPass (plan-create-closed-regions) //----- //
#bounds = #plan.bounds<none>
#bounds1 = #plan.bounds<shape, [8, 8], [8, 8]>
module attributes {executor.process_grid_shape = array<i64: 1, 1>, plan.memory_space = #plan.memory_space<device>} {
  gpu.module @tilegpu_kernels attributes {kernel.gpu_module_kind = #kernel.gpu_module_kind.default} {
    func.func @tiled_gemm(%arg0: memref<8x16xf32>, %arg1: memref<16x32xf32>, %arg2: memref<8x32xf32>) {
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
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8x16xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32xf32>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8xf32>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<8x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<8x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>} {
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
    %0 = executor.abi.recv %arg0 : tensor<8x16xf32>
    %1 = executor.abi.recv %arg1 : tensor<16x32xf32>
    %2 = executor.abi.recv %arg2 : tensor<32xf32>
    %3 = executor.abi.recv %arg3 : tensor<32x8xf32>
    %4 = executor.abi.recv %arg4 : tensor<8xf32>
    %5 = tensor.empty() : tensor<8x32xf32>
    %6 = kernel.call @tilegpu_kernels::@tiled_gemm grid[%c4, %c1, %c1] block[%c8, %c8, %c1] (%0, %1) outs(%5) : (tensor<8x16xf32>, tensor<16x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
    %7 = tensor.empty() : tensor<8x8xf32>
    %8 = plan.dps_cluster target(#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>)
     inputs(%2, %3, %4, %6 : tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>, tensor<8x32xf32>)
     outs(%7 : tensor<8x8xf32>)
     in_attrs [#bounds, #bounds, #bounds, #bounds]
     res_attrs [#bounds1] -> tensor<8x8xf32> {
    ^bb0(%in: tensor<32xf32>, %in_0: tensor<32x8xf32>, %in_1: tensor<8xf32>, %in_2: tensor<8x32xf32>, %out: tensor<8x8xf32>):
      %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
      %10 = stablehlo.broadcast_in_dim %in, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
      %11 = stablehlo.add %in_2, %10 : tensor<8x32xf32>
      %12 = stablehlo.maximum %11, %cst_3 : tensor<8x32xf32>
      %13 = stablehlo.dot_general %12, %in_0, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
      %14 = stablehlo.broadcast_in_dim %in_1, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
      %15 = stablehlo.add %13, %14 : tensor<8x8xf32>
      yield %15 : tensor<8x8xf32>
    }
    %9 = executor.abi.send %8 to %arg5 : tensor<8x8xf32>
    return %9 : tensor<8x8xf32>
  }
}


