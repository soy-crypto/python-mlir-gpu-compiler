// -----// IR Dump After PlanOutlineConstantFoldableSubgraphsPass (plan-outline-constant-foldable-subgraphs) //----- //
module attributes {executor.process_grid_shape = array<i64: 1, 1>, plan.backends = [#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>, #plan.kernel_backend<benefit = 2>, #plan.host_backend<benefit = 1>], plan.memory_space = #plan.memory_space<device>} {
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8x16xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32xf32>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8xf32>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<8x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<8x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>} {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
    %0 = executor.abi.recv %arg0 : tensor<8x16xf32>
    %1 = executor.abi.recv %arg1 : tensor<16x32xf32>
    %2 = executor.abi.recv %arg2 : tensor<32xf32>
    %3 = executor.abi.recv %arg3 : tensor<32x8xf32>
    %4 = executor.abi.recv %arg4 : tensor<8xf32>
    %5 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
    %6 = stablehlo.broadcast_in_dim %2, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
    %7 = stablehlo.add %5, %6 : tensor<8x32xf32>
    %8 = stablehlo.maximum %7, %cst : tensor<8x32xf32>
    %9 = stablehlo.dot_general %8, %3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
    %10 = stablehlo.broadcast_in_dim %4, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
    %11 = stablehlo.add %9, %10 : tensor<8x8xf32>
    %12 = executor.abi.send %11 to %arg5 : tensor<8x8xf32>
    return %12 : tensor<8x8xf32>
  }
}


