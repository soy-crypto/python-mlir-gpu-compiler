// -----// IR Dump After CSE (cse) //----- //
gpu.module @tilegpu_kernels [#nvvm.target<chip = "sm_86", flags = {spec = #dlti.target_device_spec<"maxSharedMemoryPerBlockKb" = 48 : i64, "maxRegisterPerBlock" = 65536 : i64>}>] attributes {kernel.gpu_module_kind = #kernel.gpu_module_kind.default} {
  llvm.mlir.global private @__shared_memory___0() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<8 x array<8 x f32>>
  llvm.mlir.global private @__shared_memory__() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<8 x array<8 x f32>>
  llvm.func @tiled_gemm(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) attributes {nvvm.kernel} {
    %0 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64)>
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(ptr, ptr, i64)> 
    %2 = llvm.insertvalue %arg0, %1[1] : !llvm.struct<(ptr, ptr, i64)> 
    %3 = llvm.mlir.constant(0 : index) : i64
    %4 = llvm.insertvalue %3, %2[2] : !llvm.struct<(ptr, ptr, i64)> 
    %5 = llvm.insertvalue %arg1, %0[0] : !llvm.struct<(ptr, ptr, i64)> 
    %6 = llvm.insertvalue %arg1, %5[1] : !llvm.struct<(ptr, ptr, i64)> 
    %7 = llvm.insertvalue %3, %6[2] : !llvm.struct<(ptr, ptr, i64)> 
    %8 = llvm.insertvalue %arg2, %0[0] : !llvm.struct<(ptr, ptr, i64)> 
    %9 = llvm.insertvalue %arg2, %8[1] : !llvm.struct<(ptr, ptr, i64)> 
    %10 = llvm.insertvalue %3, %9[2] : !llvm.struct<(ptr, ptr, i64)> 
    %11 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    %12 = llvm.mlir.constant(16 : index) : i64
    %13 = llvm.mlir.constant(8 : index) : i64
    %14 = llvm.mlir.constant(1 : index) : i64
    %15 = llvm.mlir.constant(64 : index) : i64
    %16 = llvm.mlir.zero : !llvm.ptr
    %17 = llvm.getelementptr %16[%15] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %18 = llvm.mlir.addressof @__shared_memory___0 : !llvm.ptr<3>
    %19 = llvm.getelementptr %18[0, 0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x array<8 x f32>>
    %20 = llvm.mlir.constant(3735928559 : index) : i64
    %21 = llvm.inttoptr %20 : i64 to !llvm.ptr<3>
    %22 = llvm.mlir.poison : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)>
    %23 = llvm.insertvalue %21, %22[0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %24 = llvm.insertvalue %19, %23[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %25 = llvm.insertvalue %3, %24[2] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %26 = llvm.insertvalue %13, %25[3, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %27 = llvm.insertvalue %13, %26[3, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %28 = llvm.insertvalue %13, %27[4, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %29 = llvm.insertvalue %14, %28[4, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %30 = llvm.mlir.addressof @__shared_memory__ : !llvm.ptr<3>
    %31 = llvm.getelementptr %30[0, 0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x array<8 x f32>>
    %32 = llvm.insertvalue %31, %23[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %33 = llvm.insertvalue %3, %32[2] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %34 = llvm.insertvalue %13, %33[3, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %35 = llvm.insertvalue %13, %34[3, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %36 = llvm.insertvalue %13, %35[4, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %37 = llvm.insertvalue %14, %36[4, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %38 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %39 = llvm.extractvalue %10[0] : !llvm.struct<(ptr, ptr, i64)> 
    %40 = llvm.extractvalue %10[1] : !llvm.struct<(ptr, ptr, i64)> 
    %41 = llvm.insertvalue %39, %38[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %42 = llvm.insertvalue %40, %41[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %43 = llvm.insertvalue %3, %42[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %44 = llvm.insertvalue %13, %43[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %45 = llvm.mlir.constant(32 : index) : i64
    %46 = llvm.insertvalue %45, %44[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %47 = llvm.insertvalue %45, %46[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %48 = llvm.insertvalue %14, %47[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %49 = llvm.extractvalue %7[0] : !llvm.struct<(ptr, ptr, i64)> 
    %50 = llvm.extractvalue %7[1] : !llvm.struct<(ptr, ptr, i64)> 
    %51 = llvm.insertvalue %49, %38[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %52 = llvm.insertvalue %50, %51[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %53 = llvm.insertvalue %3, %52[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %54 = llvm.insertvalue %12, %53[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %55 = llvm.insertvalue %45, %54[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %56 = llvm.insertvalue %45, %55[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %57 = llvm.insertvalue %14, %56[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %58 = llvm.extractvalue %4[0] : !llvm.struct<(ptr, ptr, i64)> 
    %59 = llvm.extractvalue %4[1] : !llvm.struct<(ptr, ptr, i64)> 
    %60 = llvm.insertvalue %58, %38[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %61 = llvm.insertvalue %59, %60[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %62 = llvm.insertvalue %3, %61[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %63 = llvm.insertvalue %13, %62[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %64 = llvm.insertvalue %12, %63[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %65 = llvm.insertvalue %12, %64[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %66 = llvm.insertvalue %14, %65[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %67 = nvvm.read.ptx.sreg.ctaid.x : i32
    %68 = llvm.sext %67 : i32 to i64
    %69 = nvvm.read.ptx.sreg.ctaid.y : i32
    %70 = llvm.sext %69 : i32 to i64
    %71 = nvvm.read.ptx.sreg.tid.x : i32
    %72 = llvm.sext %71 : i32 to i64
    %73 = nvvm.read.ptx.sreg.tid.y : i32
    %74 = llvm.sext %73 : i32 to i64
    %75 = llvm.mul %70, %13 : i64
    %76 = llvm.mul %68, %13 : i64
    %77 = llvm.add %75, %74 : i64
    %78 = llvm.add %76, %72 : i64
    llvm.br ^bb1(%3, %11 : i64, f32)
  ^bb1(%79: i64, %80: f32):  // 2 preds: ^bb0, ^bb5
    %81 = llvm.icmp "slt" %79, %12 : i64
    llvm.cond_br %81, ^bb2, ^bb6
  ^bb2:  // pred: ^bb1
    %82 = llvm.add %79, %72 : i64
    %83 = llvm.add %79, %74 : i64
    %84 = llvm.extractvalue %66[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %85 = llvm.mul %77, %12 overflow<nsw, nuw> : i64
    %86 = llvm.add %85, %82 overflow<nsw, nuw> : i64
    %87 = llvm.getelementptr inbounds|nuw %84[%86] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %88 = llvm.load %87 : !llvm.ptr -> f32
    %89 = llvm.extractvalue %57[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %90 = llvm.mul %83, %45 overflow<nsw, nuw> : i64
    %91 = llvm.add %90, %78 overflow<nsw, nuw> : i64
    %92 = llvm.getelementptr inbounds|nuw %89[%91] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %93 = llvm.load %92 : !llvm.ptr -> f32
    %94 = llvm.extractvalue %29[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %95 = llvm.mul %74, %13 overflow<nsw, nuw> : i64
    %96 = llvm.add %95, %72 overflow<nsw, nuw> : i64
    %97 = llvm.getelementptr inbounds|nuw %94[%96] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    llvm.store %88, %97 : f32, !llvm.ptr<3>
    %98 = llvm.extractvalue %37[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %99 = llvm.getelementptr inbounds|nuw %98[%96] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    llvm.store %93, %99 : f32, !llvm.ptr<3>
    nvvm.barrier0
    llvm.br ^bb3(%3, %80 : i64, f32)
  ^bb3(%100: i64, %101: f32):  // 2 preds: ^bb2, ^bb4
    %102 = llvm.icmp "slt" %100, %13 : i64
    llvm.cond_br %102, ^bb4, ^bb5
  ^bb4:  // pred: ^bb3
    %103 = llvm.add %95, %100 overflow<nsw, nuw> : i64
    %104 = llvm.getelementptr inbounds|nuw %94[%103] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    %105 = llvm.load %104 : !llvm.ptr<3> -> f32
    %106 = llvm.mul %100, %13 overflow<nsw, nuw> : i64
    %107 = llvm.add %106, %72 overflow<nsw, nuw> : i64
    %108 = llvm.getelementptr inbounds|nuw %98[%107] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    %109 = llvm.load %108 : !llvm.ptr<3> -> f32
    %110 = llvm.fmul %105, %109 : f32
    %111 = llvm.fadd %110, %101 : f32
    %112 = llvm.add %100, %14 : i64
    llvm.br ^bb3(%112, %111 : i64, f32)
  ^bb5:  // pred: ^bb3
    nvvm.barrier0
    %113 = llvm.add %79, %13 : i64
    llvm.br ^bb1(%113, %101 : i64, f32)
  ^bb6:  // pred: ^bb1
    %114 = llvm.extractvalue %48[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %115 = llvm.mul %77, %45 overflow<nsw, nuw> : i64
    %116 = llvm.add %115, %78 overflow<nsw, nuw> : i64
    %117 = llvm.getelementptr inbounds|nuw %114[%116] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %80, %117 : f32, !llvm.ptr
    llvm.return
  }
}

