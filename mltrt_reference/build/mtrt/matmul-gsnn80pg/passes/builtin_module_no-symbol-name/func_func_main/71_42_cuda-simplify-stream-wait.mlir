// -----// IR Dump After CUDASimplifyStreamWaitPass (cuda-simplify-stream-wait) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<16x32xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32x8xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byref, memref<16x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) attributes {executor.func_abi = (memref<16x32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>) -> memref<16x8xf32, #plan.memory_space<device>>} {
  %c0_i32 = arith.constant 0 : i32
  %0 = cuda.get_program_device %c0_i32 : i32
  %1 = cuda.get_global_stream device(%0) [0]
  %2 = cuda.get_global_stream device(%0) [1]
  %3 = cuda.get_global_stream device(%0) [2]
  %4 = cuda.event.create_on_stream %1 : !cuda.stream
  cuda.stream.wait_event %2, %4
  cuda.stream.wait_event %3, %4
  cuda.event.release %4 : !cuda.event
  %5 = executor.abi.recv %arg2 : memref<16x8xf32, #plan.memory_space<device>>
  %6 = executor.abi.recv %arg0 : memref<16x32xf32, #plan.memory_space<device>>
  %7 = executor.abi.recv %arg1 : memref<32x8xf32, #plan.memory_space<device>>
  %8 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  trtrt.enqueue %8 stream(%3) (%6, %7) outs(%5) : (memref<16x32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>) -> memref<16x8xf32, #plan.memory_space<device>>
  %9 = cuda.event.create_on_stream %2 : !cuda.stream
  %10 = cuda.event.create_on_stream %3 : !cuda.stream
  cuda.stream.wait_event %1, %9
  cuda.event.release %9 : !cuda.event
  cuda.stream.wait_event %1, %10
  cuda.event.release %10 : !cuda.event
  return
}

