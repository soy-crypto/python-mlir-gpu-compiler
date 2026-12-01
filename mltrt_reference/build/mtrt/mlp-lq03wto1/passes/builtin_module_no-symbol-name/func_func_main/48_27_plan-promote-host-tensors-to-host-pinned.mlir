// -----// IR Dump After PlanPromoteHostTensorsToHostPinnedPass (plan-promote-host-tensors-to-host-pinned) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8x16xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32xf32, #plan.memory_space<device>>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32, #plan.memory_space<device>>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<8xf32, #plan.memory_space<device>>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<8x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<8x8xf32, #plan.memory_space<device>> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<8x16xf32>, tensor<16x32xf32>, tensor<32xf32>, tensor<32x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>} {
  %c0_i32 = arith.constant 0 : i32
  %0 = cuda.get_program_device %c0_i32 : i32
  %1 = cuda.get_global_stream device(%0) [0]
  %2 = executor.abi.recv %arg0 : tensor<8x16xf32, #plan.memory_space<device>>
  %3 = executor.abi.recv %arg1 : tensor<16x32xf32, #plan.memory_space<device>>
  %4 = executor.abi.recv %arg2 : tensor<32xf32, #plan.memory_space<device>>
  %5 = executor.abi.recv %arg3 : tensor<32x8xf32, #plan.memory_space<device>>
  %6 = executor.abi.recv %arg4 : tensor<8xf32, #plan.memory_space<device>>
  %7 = tensor.empty() : tensor<8x8xf32, #plan.memory_space<device>>
  %8 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  %9 = trtrt.enqueue %8 stream(%1) (%2, %3, %4, %5, %6) outs(%7) : (tensor<8x16xf32, #plan.memory_space<device>>, tensor<16x32xf32, #plan.memory_space<device>>, tensor<32xf32, #plan.memory_space<device>>, tensor<32x8xf32, #plan.memory_space<device>>, tensor<8xf32, #plan.memory_space<device>>) -> tensor<8x8xf32, #plan.memory_space<device>>
  %10 = executor.abi.send %9 to %arg5 : tensor<8x8xf32, #plan.memory_space<device>>
  return %10 : tensor<8x8xf32, #plan.memory_space<device>>
}

