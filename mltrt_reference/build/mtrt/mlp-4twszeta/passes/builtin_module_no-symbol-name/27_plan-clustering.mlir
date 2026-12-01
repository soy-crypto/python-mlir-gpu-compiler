// -----// IR Dump After ClusteringPass (plan-clustering) //----- //
module attributes {executor.process_grid_shape = array<i64: 1, 1>, plan.memory_space = #plan.memory_space<device>} {
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8x16xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32xf32>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8xf32>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<8x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<8x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>} {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
    %0 = executor.abi.recv %arg0 : tensor<8x16xf32>
    %1 = executor.abi.recv %arg1 : tensor<16x32xf32>
    %2 = executor.abi.recv %arg2 : tensor<32xf32>
    %3 = executor.abi.recv %arg3 : tensor<32x8xf32>
    %4 = executor.abi.recv %arg4 : tensor<8xf32>
    %5 = plan.cluster target(#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>) attributes {__cluster_target__ = #plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>} -> tensor<8x8xf32> {
      %7 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
      %8 = stablehlo.broadcast_in_dim %2, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
      %9 = stablehlo.add %7, %8 : tensor<8x32xf32>
      %10 = stablehlo.maximum %9, %cst : tensor<8x32xf32>
      %11 = stablehlo.dot_general %10, %3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
      %12 = stablehlo.broadcast_in_dim %4, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
      %13 = stablehlo.add %11, %12 : tensor<8x8xf32>
      yield %13 : tensor<8x8xf32>
    }
    %6 = executor.abi.send %5 to %arg5 : tensor<8x8xf32>
    return %6 : tensor<8x8xf32>
  }
}


