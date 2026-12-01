// -----// IR Dump After Canonicalizer (canonicalize) //----- //
func.func @tensorrt_cluster(%arg0: tensor<16x32xf32>, %arg1: tensor<32x8xf32>) -> (tensor<16x8xf32> {tensorrt.shape_profile = #tensorrt.shape_profile<min = [16, 8], opt = [16, 8], max = [16, 8]>}) attributes {cluster.tensorrt} {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

