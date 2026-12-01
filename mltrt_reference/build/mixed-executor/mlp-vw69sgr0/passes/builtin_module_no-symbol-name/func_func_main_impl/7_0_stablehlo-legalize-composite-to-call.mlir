// -----// IR Dump After StablehloLegalizeCompositeToCallPass (stablehlo-legalize-composite-to-call) //----- //
func.func private @main_impl(%arg0: tensor<8x16xf32>, %arg1: tensor<16x32xf32>, %arg2: tensor<32xf32>, %arg3: tensor<32x8xf32>, %arg4: tensor<8xf32>) -> (tensor<8x8xf32> {plan.result_slot = 0 : i32}) {
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c1_0 = arith.constant 1 : index
  %0 = tensor.empty() : tensor<8x32xf32>
  %1 = kernel.call @tilegpu_kernels::@tiled_gemm grid[%c4, %c1, %c1_0] block[%c8, %c8, %c1_0] (%arg0, %arg1) outs(%0) : (tensor<8x16xf32>, tensor<16x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
  %2 = stablehlo.broadcast_in_dim %arg2, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
  %3 = stablehlo.add %1, %2 : tensor<8x32xf32>
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
  %4 = stablehlo.maximum %3, %cst : tensor<8x32xf32>
  %5 = stablehlo.dot_general %4, %arg3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
  %6 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
  %7 = stablehlo.add %5, %6 : tensor<8x8xf32>
  return %7 : tensor<8x8xf32>
}

