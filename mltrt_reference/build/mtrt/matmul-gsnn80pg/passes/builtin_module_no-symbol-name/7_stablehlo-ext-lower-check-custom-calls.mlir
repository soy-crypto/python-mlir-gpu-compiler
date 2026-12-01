// -----// IR Dump After StablehloLowerCheckCustomCallsPass (stablehlo-ext-lower-check-custom-calls) //----- //
module attributes {plan.backends = [#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>, #plan.kernel_backend<benefit = 2>, #plan.host_backend<benefit = 1>], plan.memory_space = #plan.memory_space<device>} {
  func.func private @main_impl(%arg0: tensor<16x32xf32>, %arg1: tensor<32x8xf32>) -> (tensor<16x8xf32> {plan.result_slot = 0 : i32}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
    return %0 : tensor<16x8xf32>
  }
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<16x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<16x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>} {
    %0 = executor.abi.recv %arg0 : tensor<16x32xf32>
    %1 = executor.abi.recv %arg1 : tensor<32x8xf32>
    %2 = call @main_impl(%0, %1) : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
    %3 = executor.abi.send %2 to %arg2 : tensor<16x8xf32>
    return %3 : tensor<16x8xf32>
  }
}


