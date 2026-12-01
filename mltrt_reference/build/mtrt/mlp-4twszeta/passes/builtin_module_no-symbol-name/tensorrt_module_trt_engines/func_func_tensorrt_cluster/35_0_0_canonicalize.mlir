// -----// IR Dump After Canonicalizer (canonicalize) //----- //
func.func @tensorrt_cluster(%arg0: tensor<8x16xf32>, %arg1: tensor<16x32xf32>, %arg2: tensor<32xf32>, %arg3: tensor<32x8xf32>, %arg4: tensor<8xf32>) -> (tensor<8x8xf32> {tensorrt.shape_profile = #tensorrt.shape_profile<min = [8, 8], opt = [8, 8], max = [8, 8]>}) attributes {cluster.tensorrt} {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
  %1 = stablehlo.broadcast_in_dim %arg2, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
  %2 = stablehlo.add %0, %1 : tensor<8x32xf32>
  %3 = stablehlo.maximum %2, %cst : tensor<8x32xf32>
  %4 = stablehlo.dot_general %3, %arg3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
  %5 = stablehlo.broadcast_in_dim %arg4, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
  %6 = stablehlo.add %4, %5 : tensor<8x8xf32>
  return %6 : tensor<8x8xf32>
}

