// -----// IR Dump After CreateClosedRegionsPass (plan-create-closed-regions) //----- //
#bounds = #plan.bounds<none>
#bounds1 = #plan.bounds<shape, [16, 8], [16, 8]>
module attributes {executor.process_grid_shape = array<i64: 1, 1>, plan.memory_space = #plan.memory_space<device>} {
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<16x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<16x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>} {
    %0 = executor.abi.recv %arg0 : tensor<16x32xf32>
    %1 = executor.abi.recv %arg1 : tensor<32x8xf32>
    %2 = tensor.empty() : tensor<16x8xf32>
    %3 = plan.dps_cluster target(#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>)
     inputs(%0, %1 : tensor<16x32xf32>, tensor<32x8xf32>)
     outs(%2 : tensor<16x8xf32>)
     in_attrs [#bounds, #bounds]
     res_attrs [#bounds1] -> tensor<16x8xf32> {
    ^bb0(%in: tensor<16x32xf32>, %in_0: tensor<32x8xf32>, %out: tensor<16x8xf32>):
      %5 = stablehlo.dot_general %in, %in_0, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
      yield %5 : tensor<16x8xf32>
    }
    %4 = executor.abi.send %3 to %arg2 : tensor<16x8xf32>
    return %4 : tensor<16x8xf32>
  }
}


