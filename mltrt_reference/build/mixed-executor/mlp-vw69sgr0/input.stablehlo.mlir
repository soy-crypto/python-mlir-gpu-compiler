module {
  func.func @main(%arg0: tensor<8x16xf32>, %arg1: tensor<16x32xf32>, %arg2: tensor<32xf32>, %arg3: tensor<32x8xf32>, %arg4: tensor<8xf32>) -> tensor<8x8xf32> {
    %v2 = "stablehlo.dot_general"(%arg0, %arg1) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<8x16xf32>, tensor<16x32xf32>) -> tensor<8x32xf32>
    %v4_bias = "stablehlo.broadcast_in_dim"(%arg2) {broadcast_dimensions = array<i64: 1>} : (tensor<32xf32>) -> tensor<8x32xf32>
    %v4 = "stablehlo.add"(%v2, %v4_bias) : (tensor<8x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
    %v5_zero = "stablehlo.constant"() {value = dense<0.0> : tensor<8x32xf32>} : () -> tensor<8x32xf32>
    %v5 = "stablehlo.maximum"(%v4, %v5_zero) : (tensor<8x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
    %v7 = "stablehlo.dot_general"(%v5, %arg3) {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]} : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
    %v9_bias = "stablehlo.broadcast_in_dim"(%arg4) {broadcast_dimensions = array<i64: 1>} : (tensor<8xf32>) -> tensor<8x8xf32>
    %v9 = "stablehlo.add"(%v7, %v9_bias) : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    return %v9 : tensor<8x8xf32>
  }
}
