// -----// IR Dump After CSE (cse) //----- //
func.func public @main(%arg0: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<8x16xf32, #plan.memory_space<device>>>}, %arg1: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<16x32xf32, #plan.memory_space<device>>>}, %arg2: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32xf32, #plan.memory_space<device>>>}, %arg3: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<32x8xf32, #plan.memory_space<device>>>}, %arg4: !executor.ptr<host> {executor.abi = #executor.arg<byval, memref<8xf32, #plan.memory_space<device>>>}, %arg5: !executor.ptr<host> {executor.abi = #executor.arg<byref, memref<8x8xf32, #plan.memory_space<device>>>, executor.result_slot = 0 : i32, plan.result_slot = 0 : i32}) attributes {executor.func_abi = (memref<8x16xf32, #plan.memory_space<device>>, memref<16x32xf32, #plan.memory_space<device>>, memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>} {
  %c0_i32 = arith.constant 0 : i32
  %0 = cuda.get_program_device %c0_i32 : i32
  %1 = cuda.get_global_stream device(%0) [0]
  %2 = cuda.get_global_stream device(%0) [1]
  %3 = cuda.get_global_stream device(%0) [2]
  %4 = cuda.event.create_on_stream %1 : !cuda.stream
  cuda.stream.wait_event %2, %4
  cuda.stream.wait_event %3, %4
  cuda.event.release %4 : !cuda.event
  %c8_i32 = arith.constant 8 : i32
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %5 = executor.abi.recv %arg5 : memref<8x8xf32, #plan.memory_space<device>>
  %6 = executor.abi.recv %arg0 : memref<8x16xf32, #plan.memory_space<device>>
  %7 = executor.abi.recv %arg1 : memref<16x32xf32, #plan.memory_space<device>>
  %8 = executor.abi.recv %arg2 : memref<32xf32, #plan.memory_space<device>>
  %9 = executor.abi.recv %arg3 : memref<32x8xf32, #plan.memory_space<device>>
  %10 = executor.abi.recv %arg4 : memref<8xf32, #plan.memory_space<device>>
  %11 = executor.get_global @workspace_2 : memref<8x32xf32, #plan.memory_space<device>>
  %12 = executor.get_global @workspace_0 : memref<8x16xf32, #plan.memory_space<device>>
  cuda.copy_d2d stream(%2) %6, %12 : memref<8x16xf32, #plan.memory_space<device>> to memref<8x16xf32, #plan.memory_space<device>>
  %13 = cuda.event.create_on_stream %2 : !cuda.stream
  %14 = executor.get_global @workspace_1 : memref<16x32xf32, #plan.memory_space<device>>
  cuda.copy_d2d stream(%2) %7, %14 : memref<16x32xf32, #plan.memory_space<device>> to memref<16x32xf32, #plan.memory_space<device>>
  %15 = cuda.event.create_on_stream %2 : !cuda.stream
  %16 = cuda.get_function "tiled_gemm" from @tilegpu_kernels_cuModule_0
  %base_buffer, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %12 : memref<8x16xf32, #plan.memory_space<device>> -> memref<f32, #plan.memory_space<device>>, index, index, index, index, index
  %base_buffer_0, %offset_1, %sizes_2:2, %strides_3:2 = memref.extract_strided_metadata %14 : memref<16x32xf32, #plan.memory_space<device>> -> memref<f32, #plan.memory_space<device>>, index, index, index, index, index
  %base_buffer_4, %offset_5, %sizes_6:2, %strides_7:2 = memref.extract_strided_metadata %11 : memref<8x32xf32, #plan.memory_space<device>> -> memref<f32, #plan.memory_space<device>>, index, index, index, index, index
  cuda.stream.wait_event %3, %13
  cuda.stream.wait_event %3, %15
  cuda.launch %16(%base_buffer, %base_buffer_0, %base_buffer_4 : memref<f32, #plan.memory_space<device>>, memref<f32, #plan.memory_space<device>>, memref<f32, #plan.memory_space<device>>) with
   grid(%c4_i32, %c1_i32, %c1_i32)
   block(%c8_i32, %c8_i32, %c1_i32)
   smem(%c0_i32) stream(%3)
  %17 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  cuda.stream.wait_event %3, %13
  cuda.stream.wait_event %3, %15
  trtrt.enqueue %17 stream(%3) (%8, %9, %10, %11) outs(%5) : (memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>, memref<8x32xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>
  cuda.event.release %15 : !cuda.event
  cuda.event.release %13 : !cuda.event
  %18 = cuda.event.create_on_stream %2 : !cuda.stream
  %19 = cuda.event.create_on_stream %3 : !cuda.stream
  cuda.stream.wait_event %1, %18
  cuda.event.release %18 : !cuda.event
  cuda.stream.wait_event %1, %19
  cuda.event.release %19 : !cuda.event
  return
}

