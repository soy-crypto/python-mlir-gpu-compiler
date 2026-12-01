// -----// IR Dump After CUDAExpandOpsPass (cuda-expand-ops) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<8x16xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<16x32xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32xf32, #plan.memory_space<device>>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32x8xf32, #plan.memory_space<device>>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<8xf32, #plan.memory_space<device>>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, memref<8x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) attributes {executor.func_abi = (memref<8x16xf32, #plan.memory_space<device>>, memref<16x32xf32, #plan.memory_space<device>>, memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>} {
  %c0_i32 = arith.constant 0 : i32
  %0 = cuda.get_program_device %c0_i32 : i32
  %1 = cuda.get_global_stream device(%0) [0]
  %2 = cuda.get_global_stream device(%0) [1]
  %3 = cuda.get_global_stream device(%0) [2]
  %4 = cuda.event.create device(%0)
  cuda.stream.record_event %1, %4
  cuda.stream.wait_event %2, %4
  cuda.stream.wait_event %3, %4
  cuda.event.release %4 : !cuda.event
  %5 = executor.abi.recv %arg5 : memref<8x8xf32, #plan.memory_space<device>>
  %6 = executor.abi.recv %arg0 : memref<8x16xf32, #plan.memory_space<device>>
  %7 = executor.abi.recv %arg1 : memref<16x32xf32, #plan.memory_space<device>>
  %8 = executor.abi.recv %arg2 : memref<32xf32, #plan.memory_space<device>>
  %9 = executor.abi.recv %arg3 : memref<32x8xf32, #plan.memory_space<device>>
  %10 = executor.abi.recv %arg4 : memref<8xf32, #plan.memory_space<device>>
  %11 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  trtrt.enqueue %11 stream(%3) (%6, %7, %8, %9, %10) outs(%5) : (memref<8x16xf32, #plan.memory_space<device>>, memref<16x32xf32, #plan.memory_space<device>>, memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>
  %12 = cuda.event.create device(%0)
  cuda.stream.record_event %2, %12
  %13 = cuda.event.create device(%0)
  cuda.stream.record_event %3, %13
  cuda.stream.wait_event %1, %12
  cuda.event.release %12 : !cuda.event
  cuda.stream.wait_event %1, %13
  cuda.event.release %13 : !cuda.event
  return
}

