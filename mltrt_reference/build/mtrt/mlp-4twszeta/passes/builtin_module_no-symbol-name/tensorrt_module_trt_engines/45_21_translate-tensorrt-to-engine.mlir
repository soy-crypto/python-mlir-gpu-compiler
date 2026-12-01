// -----// IR Dump After TranslateToTensorRTEnginePass (translate-tensorrt-to-engine) //----- //
tensorrt.module @trt_engines {
  func.func @tensorrt_cluster(%arg0: tensor<8x16xf32>, %arg1: tensor<16x32xf32>, %arg2: tensor<32xf32>, %arg3: tensor<32x8xf32>, %arg4: tensor<8xf32>) -> (tensor<8x8xf32> {tensorrt.shape_profile = #tensorrt.shape_profile<min = [8, 8], opt = [8, 8], max = [8, 8]>}) attributes {cluster.tensorrt, tensorrt.engine = dense_resource<tensorrt_engine> : tensor<138284xi8>} {
    %0 = tensorrt.einsum {equation = "ba,ac->bc"} ins(%arg0, %arg1 : tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
    %1 = tensorrt.shuffle {first_transpose = array<i64: 0>, reshape = array<i64: 1, 32>, second_transpose = array<i64: 0, 1>, zero_is_placeholder = false} ins(%arg2 : tensor<32xf32>) -> tensor<1x32xf32>
    %2 = tensorrt.element_wise <kSUM>(%0, %1 : tensor<8x32xf32>, tensor<1x32xf32>) -> tensor<8x32xf32>
    %3 = tensorrt.activation {activationType = #tensorrt.activation_type<kRELU>} %2 : tensor<8x32xf32>
    %4 = tensorrt.einsum {equation = "ba,ac->bc"} ins(%3, %arg3 : tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
    %5 = tensorrt.shuffle {first_transpose = array<i64: 0>, reshape = array<i64: 1, 8>, second_transpose = array<i64: 0, 1>, zero_is_placeholder = false} ins(%arg4 : tensor<8xf32>) -> tensor<1x8xf32>
    %6 = tensorrt.element_wise <kSUM>(%4, %5 : tensor<8x8xf32>, tensor<1x8xf32>) -> tensor<8x8xf32>
    return %6 : tensor<8x8xf32>
  }
}

