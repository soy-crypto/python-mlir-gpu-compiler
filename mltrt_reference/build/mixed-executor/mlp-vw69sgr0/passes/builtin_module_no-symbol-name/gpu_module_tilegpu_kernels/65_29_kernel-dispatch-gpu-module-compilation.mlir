// -----// IR Dump After DispatchGPUModuleCompilationPass (kernel-dispatch-gpu-module-compilation) //----- //
gpu.module @tilegpu_kernels [#nvvm.target<chip = "sm_86", flags = {spec = #dlti.target_device_spec<"maxSharedMemoryPerBlockKb" = 48 : i64, "maxRegisterPerBlock" = 65536 : i64>}>] attributes {kernel.gpu_module_kind = #kernel.gpu_module_kind.default, kernel.ptx_data = dense_resource<gpu.module.kernels.ptx_data> : tensor<3756xi8>} {
  llvm.mlir.global private @__shared_memory___0() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<8 x array<8 x f32>>
  llvm.mlir.global private @__shared_memory__() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<8 x array<8 x f32>>
  llvm.func @tiled_gemm(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) attributes {nvvm.kernel} {
    %0 = llvm.mlir.constant(32 : index) : i64
    %1 = llvm.mlir.addressof @__shared_memory__ : !llvm.ptr<3>
    %2 = llvm.mlir.addressof @__shared_memory___0 : !llvm.ptr<3>
    %3 = llvm.mlir.constant(1 : index) : i64
    %4 = llvm.mlir.constant(8 : index) : i64
    %5 = llvm.mlir.constant(16 : index) : i64
    %6 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    %7 = llvm.mlir.constant(0 : index) : i64
    %8 = llvm.getelementptr %2[0, 0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x array<8 x f32>>
    %9 = llvm.getelementptr %1[0, 0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x array<8 x f32>>
    %10 = nvvm.read.ptx.sreg.ctaid.x : i32
    %11 = llvm.sext %10 : i32 to i64
    %12 = nvvm.read.ptx.sreg.ctaid.y : i32
    %13 = llvm.sext %12 : i32 to i64
    %14 = nvvm.read.ptx.sreg.tid.x : i32
    %15 = llvm.sext %14 : i32 to i64
    %16 = nvvm.read.ptx.sreg.tid.y : i32
    %17 = llvm.sext %16 : i32 to i64
    %18 = llvm.mul %13, %4 : i64
    %19 = llvm.mul %11, %4 : i64
    %20 = llvm.add %18, %17 : i64
    %21 = llvm.add %19, %15 : i64
    llvm.br ^bb1(%7, %6 : i64, f32)
  ^bb1(%22: i64, %23: f32):  // 2 preds: ^bb0, ^bb5
    %24 = llvm.icmp "slt" %22, %5 : i64
    llvm.cond_br %24, ^bb2, ^bb6
  ^bb2:  // pred: ^bb1
    %25 = llvm.add %22, %15 : i64
    %26 = llvm.add %22, %17 : i64
    %27 = llvm.mul %20, %5 overflow<nsw, nuw> : i64
    %28 = llvm.add %27, %25 overflow<nsw, nuw> : i64
    %29 = llvm.getelementptr inbounds|nuw %arg0[%28] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %30 = llvm.load %29 : !llvm.ptr -> f32
    %31 = llvm.mul %26, %0 overflow<nsw, nuw> : i64
    %32 = llvm.add %31, %21 overflow<nsw, nuw> : i64
    %33 = llvm.getelementptr inbounds|nuw %arg1[%32] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %34 = llvm.load %33 : !llvm.ptr -> f32
    %35 = llvm.mul %17, %4 overflow<nsw, nuw> : i64
    %36 = llvm.add %35, %15 overflow<nsw, nuw> : i64
    %37 = llvm.getelementptr inbounds|nuw %8[%36] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    llvm.store %30, %37 : f32, !llvm.ptr<3>
    %38 = llvm.getelementptr inbounds|nuw %9[%36] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    llvm.store %34, %38 : f32, !llvm.ptr<3>
    nvvm.barrier0
    llvm.br ^bb3(%7, %23 : i64, f32)
  ^bb3(%39: i64, %40: f32):  // 2 preds: ^bb2, ^bb4
    %41 = llvm.icmp "slt" %39, %4 : i64
    llvm.cond_br %41, ^bb4, ^bb5
  ^bb4:  // pred: ^bb3
    %42 = llvm.add %35, %39 overflow<nsw, nuw> : i64
    %43 = llvm.getelementptr inbounds|nuw %8[%42] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    %44 = llvm.load %43 : !llvm.ptr<3> -> f32
    %45 = llvm.mul %39, %4 overflow<nsw, nuw> : i64
    %46 = llvm.add %45, %15 overflow<nsw, nuw> : i64
    %47 = llvm.getelementptr inbounds|nuw %9[%46] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    %48 = llvm.load %47 : !llvm.ptr<3> -> f32
    %49 = llvm.fmul %44, %48 : f32
    %50 = llvm.fadd %49, %40 : f32
    %51 = llvm.add %39, %3 : i64
    llvm.br ^bb3(%51, %50 : i64, f32)
  ^bb5:  // pred: ^bb3
    nvvm.barrier0
    %52 = llvm.add %22, %4 : i64
    llvm.br ^bb1(%52, %40 : i64, f32)
  ^bb6:  // pred: ^bb1
    %53 = llvm.mul %20, %0 overflow<nsw, nuw> : i64
    %54 = llvm.add %53, %21 overflow<nsw, nuw> : i64
    %55 = llvm.getelementptr inbounds|nuw %arg2[%54] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %23, %55 : f32, !llvm.ptr
    llvm.return
  }
}

