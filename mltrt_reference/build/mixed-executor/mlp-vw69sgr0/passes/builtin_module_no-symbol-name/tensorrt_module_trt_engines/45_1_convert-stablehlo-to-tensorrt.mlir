// -----// IR Dump After ConvertStablehloToTensorRTPass (convert-stablehlo-to-tensorrt) //----- //
tensorrt.module @trt_engines {
  func.func @tensorrt_cluster(%arg0: tensor<32xf32>, %arg1: tensor<32x8xf32>, %arg2: tensor<8xf32>, %arg3: tensor<8x32xf32>) -> (tensor<8x8xf32> {tensorrt.shape_profile = #tensorrt.shape_profile<min = [8, 8], opt = [8, 8], max = [8, 8]>}) attributes {cluster.tensorrt} {
    %cst_f32 = tensorrt.constant dense<0.000000e+00> : tensor<8x32xf32>
    %0 = tensorrt.broadcast %arg0 broadcast_dims<1> : tensor<32xf32> to tensor<8x32xf32>
    %1 = tensorrt.element_wise <kSUM>(%arg3, %0 : tensor<8x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
    %2 = tensorrt.element_wise <kMAX>(%1, %cst_f32 : tensor<8x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
    %3 = tensorrt.einsum {equation = "ba,ac->bc"} ins(%2, %arg1 : tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
    %4 = tensorrt.broadcast %arg2 broadcast_dims<1> : tensor<8xf32> to tensor<8x8xf32>
    %5 = tensorrt.element_wise <kSUM>(%3, %4 : tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    return %5 : tensor<8x8xf32>
  }
}

