// -----// IR Dump After TranslateToTensorRTEnginePass (translate-tensorrt-to-engine) //----- //
tensorrt.module @trt_engines {
  func.func @tensorrt_cluster(%arg0: tensor<32xf32>, %arg1: tensor<32x8xf32>, %arg2: tensor<8xf32>, %arg3: tensor<8x32xf32>) -> (tensor<8x8xf32> {tensorrt.shape_profile = #tensorrt.shape_profile<min = [8, 8], opt = [8, 8], max = [8, 8]>}) attributes {cluster.tensorrt, tensorrt.engine = dense_resource<tensorrt_engine> : tensor<140676xi8>} {
    %0 = tensorrt.shuffle {first_transpose = array<i64: 0>, reshape = array<i64: 1, 32>, second_transpose = array<i64: 0, 1>, zero_is_placeholder = false} ins(%arg0 : tensor<32xf32>) -> tensor<1x32xf32>
    %1 = tensorrt.element_wise <kSUM>(%arg3, %0 : tensor<8x32xf32>, tensor<1x32xf32>) -> tensor<8x32xf32>
    %2 = tensorrt.activation {activationType = #tensorrt.activation_type<kRELU>} %1 : tensor<8x32xf32>
    %3 = tensorrt.einsum {equation = "ba,ac->bc"} ins(%2, %arg1 : tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
    %4 = tensorrt.shuffle {first_transpose = array<i64: 0>, reshape = array<i64: 1, 8>, second_transpose = array<i64: 0, 1>, zero_is_placeholder = false} ins(%arg2 : tensor<8xf32>) -> tensor<1x8xf32>
    %5 = tensorrt.element_wise <kSUM>(%3, %4 : tensor<8x8xf32>, tensor<1x8xf32>) -> tensor<8x8xf32>
    return %5 : tensor<8x8xf32>
  }
}

