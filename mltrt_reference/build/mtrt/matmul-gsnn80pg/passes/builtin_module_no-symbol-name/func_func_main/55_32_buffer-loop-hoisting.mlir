// -----// IR Dump After BufferLoopHoistingPass (buffer-loop-hoisting) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<16x32xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32x8xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byref, memref<16x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (memref<16x8xf32, #plan.memory_space<device>> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (memref<16x32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>) -> memref<16x8xf32, #plan.memory_space<device>>} {
  %0 = ub.poison : memref<16x8xf32, #plan.memory_space<device>>
  %c0_i32 = arith.constant 0 : i32
  %1 = executor.abi.recv %arg2 : memref<16x8xf32, #plan.memory_space<device>>
  %2 = cuda.get_program_device %c0_i32 : i32
  %3 = cuda.get_global_stream device(%2) [0]
  %4 = executor.abi.recv %arg0 : memref<16x32xf32, #plan.memory_space<device>>
  %5 = executor.abi.recv %arg1 : memref<32x8xf32, #plan.memory_space<device>>
  %6 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  trtrt.enqueue %6 stream(%3) (%4, %5) outs(%1) : (memref<16x32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>) -> memref<16x8xf32, #plan.memory_space<device>>
  return %0 : memref<16x8xf32, #plan.memory_space<device>>
}

