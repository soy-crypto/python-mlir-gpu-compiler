// -----// IR Dump After FuncExtDuplicateFunctionEliminationPass (func-ext-duplicate-function-elimination) //----- //
#profile = #tensorrt.shape_profile<min = [16, 8], opt = [16, 8], max = [16, 8]>
module attributes {executor.process_grid_shape = array<i64: 1, 1>, plan.memory_space = #plan.memory_space<device>} {
  func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<16x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<16x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>} {
    %0 = executor.abi.recv %arg0 : tensor<16x32xf32>
    %1 = executor.abi.recv %arg1 : tensor<32x8xf32>
    %2 = tensor.empty() : tensor<16x8xf32>
    %3 = tensorrt.call @trt_engines::@tensorrt_cluster(%0, %1 : tensor<16x32xf32>, tensor<32x8xf32>) outs(%2 : tensor<16x8xf32>) -> tensor<16x8xf32>
    %4 = executor.abi.send %3 to %arg2 : tensor<16x8xf32>
    return %4 : tensor<16x8xf32>
  }
  tensorrt.module @trt_engines {
    func.func @tensorrt_cluster(%arg0: tensor<16x32xf32>, %arg1: tensor<32x8xf32>) -> (tensor<16x8xf32> {tensorrt.shape_profile = #profile}) attributes {cluster.tensorrt} {
      %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>
      return %0 : tensor<16x8xf32>
    }
  }
}


