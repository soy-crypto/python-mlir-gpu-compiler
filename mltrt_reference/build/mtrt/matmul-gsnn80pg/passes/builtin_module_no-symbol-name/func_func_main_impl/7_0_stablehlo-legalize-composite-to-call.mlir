// -----// IR Dump After StablehloLegalizeCompositeToCallPass (stablehlo-legalize-composite-to-call) //----- //
func.func private @main_impl(%arg0: tensor<16x32xf32>, %arg1: tensor<32x8xf32>) -> (tensor<16x8xf32> {plan.result_slot = 0 : i32}) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

