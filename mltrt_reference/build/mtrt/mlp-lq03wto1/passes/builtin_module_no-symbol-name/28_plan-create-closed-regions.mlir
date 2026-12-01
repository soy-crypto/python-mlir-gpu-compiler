// -----// IR Dump After CreateClosedRegionsPass (plan-create-closed-regions) //----- //
#bounds = #plan.bounds<none>
#bounds1 = #plan.bounds<shape, [8, 8], [8, 8]>
module attributes {executor.process_grid_shape = array<i64: 1, 1>, plan.memory_space = #plan.memory_space<device>} {
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8x16xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32xf32>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8xf32>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<8x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<8x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>} {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
    %0 = executor.abi.recv %arg0 : tensor<8x16xf32>
    %1 = executor.abi.recv %arg1 : tensor<16x32xf32>
    %2 = executor.abi.recv %arg2 : tensor<32xf32>
    %3 = executor.abi.recv %arg3 : tensor<32x8xf32>
    %4 = executor.abi.recv %arg4 : tensor<8xf32>
    %5 = tensor.empty() : tensor<8x8xf32>
    %6 = plan.dps_cluster target(#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>)
     inputs(%0, %1, %2, %3, %4 : tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>)
     outs(%5 : tensor<8x8xf32>)
     in_attrs [#bounds, #bounds, #bounds, #bounds, #bounds]
     res_attrs [#bounds1] -> tensor<8x8xf32> {
    ^bb0(%in: tensor<8x16xf32>, %in_0: tensor<16x32xf32>, %in_1: tensor<32xf32>, %in_2: tensor<32x8xf32>, %in_3: tensor<8xf32>, %out: tensor<8x8xf32>):
      %cst_4 = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
      %8 = stablehlo.dot_general %in, %in_0, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
      %9 = stablehlo.broadcast_in_dim %in_1, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
      %10 = stablehlo.add %8, %9 : tensor<8x32xf32>
      %11 = stablehlo.maximum %10, %cst_4 : tensor<8x32xf32>
      %12 = stablehlo.dot_general %11, %in_2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
      %13 = stablehlo.broadcast_in_dim %in_3, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
      %14 = stablehlo.add %12, %13 : tensor<8x8xf32>
      yield %14 : tensor<8x8xf32>
    }
    %7 = executor.abi.send %6 to %arg5 : tensor<8x8xf32>
    return %7 : tensor<8x8xf32>
  }
}


