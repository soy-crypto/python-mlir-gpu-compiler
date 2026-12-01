// -----// IR Dump After VerifyInputAndAssignSlotsPass (plan-verify-input-and-assign-slots) //----- //
module attributes {plan.backends = [#plan.tensorrt_backend<disallow_shape_tensor_calculations = false, benefit = 3>, #plan.kernel_backend<benefit = 2>, #plan.host_backend<benefit = 1>], plan.memory_space = #plan.memory_space<device>} {
  func.func @main(%arg0: tensor<16x32xf32>, %arg1: tensor<32x8xf32>) -> (tensor<16x8xf32> {plan.result_slot = 0 : i32}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
    return %0 : tensor<16x8xf32>
  }
}


