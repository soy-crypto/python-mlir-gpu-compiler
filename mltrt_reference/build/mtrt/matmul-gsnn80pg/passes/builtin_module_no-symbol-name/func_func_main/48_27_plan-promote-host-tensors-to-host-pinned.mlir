// -----// IR Dump After PlanPromoteHostTensorsToHostPinnedPass (plan-promote-host-tensors-to-host-pinned) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<16x32xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, tensor<32x8xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byref, tensor<16x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (tensor<16x8xf32, #plan.memory_space<device>> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (tensor<16x32xf32>, tensor<32x8xf32>) -> tensor<16x8xf32>} {
  %c0_i32 = arith.constant 0 : i32
  %0 = cuda.get_program_device %c0_i32 : i32
  %1 = cuda.get_global_stream device(%0) [0]
  %2 = executor.abi.recv %arg0 : tensor<16x32xf32, #plan.memory_space<device>>
  %3 = executor.abi.recv %arg1 : tensor<32x8xf32, #plan.memory_space<device>>
  %4 = tensor.empty() : tensor<16x8xf32, #plan.memory_space<device>>
  %5 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  %6 = trtrt.enqueue %5 stream(%1) (%2, %3) outs(%4) : (tensor<16x32xf32, #plan.memory_space<device>>, tensor<32x8xf32, #plan.memory_space<device>>) -> tensor<16x8xf32, #plan.memory_space<device>>
  %7 = executor.abi.send %6 to %arg2 : tensor<16x8xf32, #plan.memory_space<device>>
  return %7 : tensor<16x8xf32, #plan.memory_space<device>>
}

