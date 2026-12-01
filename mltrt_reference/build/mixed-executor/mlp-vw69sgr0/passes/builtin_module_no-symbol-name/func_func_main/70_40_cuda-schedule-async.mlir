// -----// IR Dump After CUDAScheduleAsyncPass (cuda-schedule-async) //----- //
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
  %c0_i32_0 = arith.constant 0 : i32
  %5 = executor.abi.recv %arg5 : memref<8x8xf32, #plan.memory_space<device>>
  %6 = cuda.get_program_device %c0_i32_0 : i32
  %7 = cuda.get_global_stream device(%6) [0]
  %8 = executor.abi.recv %arg0 : memref<8x16xf32, #plan.memory_space<device>>
  %9 = executor.abi.recv %arg1 : memref<16x32xf32, #plan.memory_space<device>>
  %10 = executor.abi.recv %arg2 : memref<32xf32, #plan.memory_space<device>>
  %11 = executor.abi.recv %arg3 : memref<32x8xf32, #plan.memory_space<device>>
  %12 = executor.abi.recv %arg4 : memref<8xf32, #plan.memory_space<device>>
  %13 = executor.get_global @workspace_2 : memref<8x32xf32, #plan.memory_space<device>>
  %14 = executor.get_global @workspace_0 : memref<8x16xf32, #plan.memory_space<device>>
  cuda.copy_d2d stream(%2) %8, %14 : memref<8x16xf32, #plan.memory_space<device>> to memref<8x16xf32, #plan.memory_space<device>>
  %15 = cuda.event.create_on_stream %2 : !cuda.stream
  %16 = executor.get_global @workspace_1 : memref<16x32xf32, #plan.memory_space<device>>
  cuda.copy_d2d stream(%2) %9, %16 : memref<16x32xf32, #plan.memory_space<device>> to memref<16x32xf32, #plan.memory_space<device>>
  %17 = cuda.event.create_on_stream %2 : !cuda.stream
  %18 = cuda.get_function "tiled_gemm" from @tilegpu_kernels_cuModule_0
  %base_buffer, %offset, %sizes:2, %strides:2 = memref.extract_strided_metadata %14 : memref<8x16xf32, #plan.memory_space<device>> -> memref<f32, #plan.memory_space<device>>, index, index, index, index, index
  %base_buffer_1, %offset_2, %sizes_3:2, %strides_4:2 = memref.extract_strided_metadata %16 : memref<16x32xf32, #plan.memory_space<device>> -> memref<f32, #plan.memory_space<device>>, index, index, index, index, index
  %base_buffer_5, %offset_6, %sizes_7:2, %strides_8:2 = memref.extract_strided_metadata %13 : memref<8x32xf32, #plan.memory_space<device>> -> memref<f32, #plan.memory_space<device>>, index, index, index, index, index
  cuda.stream.wait_event %3, %15
  cuda.stream.wait_event %3, %17
  cuda.launch %18(%base_buffer, %base_buffer_1, %base_buffer_5 : memref<f32, #plan.memory_space<device>>, memref<f32, #plan.memory_space<device>>, memref<f32, #plan.memory_space<device>>) with
   grid(%c4_i32, %c1_i32, %c1_i32)
   block(%c8_i32, %c8_i32, %c1_i32)
   smem(%c0_i32_0) stream(%3)
  %19 = trtrt.get_function @tensorrt_cluster_engine_data : !trtrt.context
  cuda.stream.wait_event %3, %15
  cuda.stream.wait_event %3, %17
  trtrt.enqueue %19 stream(%3) (%10, %11, %12, %13) outs(%5) : (memref<32xf32, #plan.memory_space<device>>, memref<32x8xf32, #plan.memory_space<device>>, memref<8xf32, #plan.memory_space<device>>, memref<8x32xf32, #plan.memory_space<device>>) -> memref<8x8xf32, #plan.memory_space<device>>
  cuda.event.release %17 : !cuda.event
  cuda.event.release %15 : !cuda.event
  %20 = cuda.event.create_on_stream %2 : !cuda.stream
  %21 = cuda.event.create_on_stream %3 : !cuda.stream
  cuda.stream.wait_event %1, %20
  cuda.event.release %20 : !cuda.event
  cuda.stream.wait_event %1, %21
  cuda.event.release %21 : !cuda.event
  return
}

