// -----// IR Dump After TargetSpecificOptimizationsPass (stablehlo-ext-target-specific-optimizations) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8x16xf32>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32xf32>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8xf32>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<8x8xf32>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<8x8xf32> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>} {
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<8x32xf32>
  %0 = executor.abi.recv %arg0 : tensor<8x16xf32>
  %1 = executor.abi.recv %arg1 : tensor<16x32xf32>
  %2 = executor.abi.recv %arg2 : tensor<32xf32>
  %3 = executor.abi.recv %arg3 : tensor<32x8xf32>
  %4 = executor.abi.recv %arg4 : tensor<8xf32>
  %5 = tensor.empty() : tensor<8x32xf32>
  %6 = kernel.call @tilegpu_kernels::@tiled_gemm grid[%c4, %c1, %c1] block[%c8, %c8, %c1] (%0, %1) outs(%5) : (tensor<8x16xf32>, tensor<16x32xf32>, tensor<8x32xf32>) -> tensor<8x32xf32>
  %7 = stablehlo.broadcast_in_dim %2, dims = [1] : (tensor<32xf32>) -> tensor<8x32xf32>
  %8 = stablehlo.add %6, %7 : tensor<8x32xf32>
  %9 = stablehlo.maximum %8, %cst : tensor<8x32xf32>
  %10 = stablehlo.dot_general %9, %3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<8x32xf32>, tensor<32x8xf32>) -> tensor<8x8xf32>
  %11 = stablehlo.broadcast_in_dim %4, dims = [1] : (tensor<8xf32>) -> tensor<8x8xf32>
  %12 = stablehlo.add %10, %11 : tensor<8x8xf32>
  %13 = executor.abi.send %12 to %arg5 : tensor<8x8xf32>
  return %13 : tensor<8x8xf32>
}

