// -----// IR Dump After BufferLoopHoistingPass (buffer-loop-hoisting) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<8x16xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<16x32xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32xf32, #plan.memory_space<device>>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32x8xf32, #plan.memory_space<device>>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<8xf32, #plan.memory_space<device>>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, memref<8x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) -> (memref<8x8xf32, #plan.memory_space<device>> {plan.result_slot = 0 : i32}) attributes {executor.func_abi = (memref<8x16xf32, #plan.memory_space<device>>, memref<16x32xf32, #plan.memory_space<device>>, memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>} {
  %0 = ub.poison : memref<8x8xf32, #plan.memory_space<device>>
  %c0_i32 = arith.constant 0 : i32
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %1 = executor.abi.recv %arg5 : memref<8x8xf32, #plan.memory_space<device>>
  %2 = cuda.get_program_device %c0_i32 : i32
  %3 = cuda.get_global_stream device(%2) [0]
  %4 = executor.abi.recv %arg0 : memref<8x16xf32, #plan.memory_space<device>>
  %5 = executor.abi.recv %arg1 : memref<16x32xf32, #plan.memory_space<device>>
  %6 = executor.abi.recv %arg2 : memref<32xf32, #plan.memory_space<device>>
  %7 = executor.abi.recv %arg3 : memref<32x8xf32, #plan.memory_space<device>>
  %8 = executor.abi.recv %arg4 : memref<8xf32, #plan.memory_space<device>>
  %alloc = memref.alloc() {alignment = 16 : i64} : memref<8x32xf32, #plan.memory_space<device>>
  %alloc_0 = memref.alloc() {alignment = 16 : i64} : memref<8x16xf32, #plan.memory_space<device>>
  memref.copy %4, %alloc_0 : memref<8x16xf32, #plan.memory_space<device>> to memref<8x16xf32, #plan.memory_space<device>>
  %alloc_1 = memref.alloc() {alignment = 16 : i64} : memref<16x32xf32, #plan.memory_space<device>>
  memref.copy %5, %alloc_1 : memref<16x32xf32, #plan.memory_space<device>> to memref<16x32xf32, #plan.memory_space<device>>
  kernel.call @tilegpu_kernels::@tiled_gemm grid[%c4, %c1, %c1] block[%c8, %c8, %c1] (%alloc_0, %alloc_1) outs(%alloc) : (memref<8x16xf32, #plan.memory_space<device>>, memref<16x32xf32, #plan.memory_space<device>>, memref<8x32xf32, #plan.memory_space<device>>) -> ()
  %9 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  trtrt.enqueue %9 stream(%3) (%6, %7, %8, %alloc) outs(%1) : (memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>, memref<8x32xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>
  return %0 : memref<8x8xf32, #plan.memory_space<device>>
}

