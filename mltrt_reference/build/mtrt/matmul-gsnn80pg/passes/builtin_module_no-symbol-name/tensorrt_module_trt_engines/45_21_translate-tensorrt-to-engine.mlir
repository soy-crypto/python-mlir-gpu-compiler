// -----// IR Dump After TranslateToTensorRTEnginePass (translate-tensorrt-to-engine) //----- //
tensorrt.module @trt_engines {
  func.func @tensorrt_cluster(%arg0: tensor<16x32xf32>, %arg1: tensor<32x8xf32>) -> (tensor<16x8xf32> {tensorrt.shape_profile = #tensorrt.shape_profile<min = [16, 8], opt = [16, 8], max = [16, 8]>}) attributes {cluster.tensorrt, tensorrt.engine = dense_resource<tensorrt_engine> : tensor<127084xi8>} {
    %0 = tensorrt.einsum {equation = "ba,ac->bc"} ins(%arg0, %arg1 : tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
    return %0 : tensor<16x8xf32>
  }
}

