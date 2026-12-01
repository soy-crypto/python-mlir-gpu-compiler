// -----// IR Dump After ReconcileUnrealizedCastsPass (reconcile-unrealized-casts) //----- //
gpu.module @tilegpu_kernels [#nvvm.target<chip = "sm_86", flags = {spec = #dlti.target_device_spec<"maxSharedMemoryPerBlockKb" = 48 : i64, "maxRegisterPerBlock" = 65536 : i64>}>] attributes {kernel.gpu_module_kind = #kernel.gpu_module_kind.default} {
  llvm.mlir.global private @__shared_memory___0() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<8 x array<8 x f32>>
  llvm.mlir.global private @__shared_memory__() {addr_space = 3 : i32, alignment = 16 : i64} : !llvm.array<8 x array<8 x f32>>
  llvm.func @tiled_gemm(%arg0: !llvm.ptr, %arg1: !llvm.ptr, %arg2: !llvm.ptr) attributes {nvvm.kernel} {
    %0 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64)>
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(ptr, ptr, i64)> 
    %2 = llvm.insertvalue %arg0, %1[1] : !llvm.struct<(ptr, ptr, i64)> 
    %3 = llvm.mlir.constant(0 : index) : i64
    %4 = llvm.insertvalue %3, %2[2] : !llvm.struct<(ptr, ptr, i64)> 
    %5 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64)>
    %6 = llvm.insertvalue %arg1, %5[0] : !llvm.struct<(ptr, ptr, i64)> 
    %7 = llvm.insertvalue %arg1, %6[1] : !llvm.struct<(ptr, ptr, i64)> 
    %8 = llvm.mlir.constant(0 : index) : i64
    %9 = llvm.insertvalue %8, %7[2] : !llvm.struct<(ptr, ptr, i64)> 
    %10 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64)>
    %11 = llvm.insertvalue %arg2, %10[0] : !llvm.struct<(ptr, ptr, i64)> 
    %12 = llvm.insertvalue %arg2, %11[1] : !llvm.struct<(ptr, ptr, i64)> 
    %13 = llvm.mlir.constant(0 : index) : i64
    %14 = llvm.insertvalue %13, %12[2] : !llvm.struct<(ptr, ptr, i64)> 
    %15 = llvm.mlir.constant(0.000000e+00 : f32) : f32
    %16 = llvm.mlir.constant(16 : index) : i64
    %17 = llvm.mlir.constant(0 : index) : i64
    %18 = llvm.mlir.constant(8 : index) : i64
    %19 = llvm.mlir.constant(1 : index) : i64
    %20 = llvm.mlir.constant(8 : index) : i64
    %21 = llvm.mlir.constant(8 : index) : i64
    %22 = llvm.mlir.constant(1 : index) : i64
    %23 = llvm.mlir.constant(64 : index) : i64
    %24 = llvm.mlir.zero : !llvm.ptr
    %25 = llvm.getelementptr %24[%23] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %26 = llvm.ptrtoint %25 : !llvm.ptr to i64
    %27 = llvm.mlir.addressof @__shared_memory___0 : !llvm.ptr<3>
    %28 = llvm.getelementptr %27[0, 0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x array<8 x f32>>
    %29 = llvm.mlir.constant(3735928559 : index) : i64
    %30 = llvm.inttoptr %29 : i64 to !llvm.ptr<3>
    %31 = llvm.mlir.poison : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)>
    %32 = llvm.insertvalue %30, %31[0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %33 = llvm.insertvalue %28, %32[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %34 = llvm.mlir.constant(0 : index) : i64
    %35 = llvm.insertvalue %34, %33[2] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %36 = llvm.insertvalue %20, %35[3, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %37 = llvm.insertvalue %21, %36[3, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %38 = llvm.insertvalue %21, %37[4, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %39 = llvm.insertvalue %22, %38[4, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %40 = llvm.mlir.constant(8 : index) : i64
    %41 = llvm.mlir.constant(8 : index) : i64
    %42 = llvm.mlir.constant(1 : index) : i64
    %43 = llvm.mlir.constant(64 : index) : i64
    %44 = llvm.mlir.zero : !llvm.ptr
    %45 = llvm.getelementptr %44[%43] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %46 = llvm.ptrtoint %45 : !llvm.ptr to i64
    %47 = llvm.mlir.addressof @__shared_memory__ : !llvm.ptr<3>
    %48 = llvm.getelementptr %47[0, 0, 0] : (!llvm.ptr<3>) -> !llvm.ptr<3>, !llvm.array<8 x array<8 x f32>>
    %49 = llvm.mlir.constant(3735928559 : index) : i64
    %50 = llvm.inttoptr %49 : i64 to !llvm.ptr<3>
    %51 = llvm.mlir.poison : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)>
    %52 = llvm.insertvalue %50, %51[0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %53 = llvm.insertvalue %48, %52[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %54 = llvm.mlir.constant(0 : index) : i64
    %55 = llvm.insertvalue %54, %53[2] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %56 = llvm.insertvalue %40, %55[3, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %57 = llvm.insertvalue %41, %56[3, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %58 = llvm.insertvalue %41, %57[4, 0] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %59 = llvm.insertvalue %42, %58[4, 1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %60 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %61 = llvm.extractvalue %14[0] : !llvm.struct<(ptr, ptr, i64)> 
    %62 = llvm.extractvalue %14[1] : !llvm.struct<(ptr, ptr, i64)> 
    %63 = llvm.insertvalue %61, %60[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %64 = llvm.insertvalue %62, %63[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %65 = llvm.mlir.constant(0 : index) : i64
    %66 = llvm.insertvalue %65, %64[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %67 = llvm.mlir.constant(8 : index) : i64
    %68 = llvm.insertvalue %67, %66[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %69 = llvm.mlir.constant(32 : index) : i64
    %70 = llvm.insertvalue %69, %68[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %71 = llvm.mlir.constant(32 : index) : i64
    %72 = llvm.insertvalue %71, %70[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %73 = llvm.mlir.constant(1 : index) : i64
    %74 = llvm.insertvalue %73, %72[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %75 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %76 = llvm.extractvalue %9[0] : !llvm.struct<(ptr, ptr, i64)> 
    %77 = llvm.extractvalue %9[1] : !llvm.struct<(ptr, ptr, i64)> 
    %78 = llvm.insertvalue %76, %75[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %79 = llvm.insertvalue %77, %78[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %80 = llvm.mlir.constant(0 : index) : i64
    %81 = llvm.insertvalue %80, %79[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %82 = llvm.mlir.constant(16 : index) : i64
    %83 = llvm.insertvalue %82, %81[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %84 = llvm.mlir.constant(32 : index) : i64
    %85 = llvm.insertvalue %84, %83[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %86 = llvm.mlir.constant(32 : index) : i64
    %87 = llvm.insertvalue %86, %85[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %88 = llvm.mlir.constant(1 : index) : i64
    %89 = llvm.insertvalue %88, %87[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %90 = llvm.mlir.poison : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)>
    %91 = llvm.extractvalue %4[0] : !llvm.struct<(ptr, ptr, i64)> 
    %92 = llvm.extractvalue %4[1] : !llvm.struct<(ptr, ptr, i64)> 
    %93 = llvm.insertvalue %91, %90[0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %94 = llvm.insertvalue %92, %93[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %95 = llvm.mlir.constant(0 : index) : i64
    %96 = llvm.insertvalue %95, %94[2] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %97 = llvm.mlir.constant(8 : index) : i64
    %98 = llvm.insertvalue %97, %96[3, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %99 = llvm.mlir.constant(16 : index) : i64
    %100 = llvm.insertvalue %99, %98[4, 0] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %101 = llvm.mlir.constant(16 : index) : i64
    %102 = llvm.insertvalue %101, %100[3, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %103 = llvm.mlir.constant(1 : index) : i64
    %104 = llvm.insertvalue %103, %102[4, 1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %105 = nvvm.read.ptx.sreg.ctaid.x : i32
    %106 = llvm.sext %105 : i32 to i64
    %107 = nvvm.read.ptx.sreg.ctaid.y : i32
    %108 = llvm.sext %107 : i32 to i64
    %109 = nvvm.read.ptx.sreg.tid.x : i32
    %110 = llvm.sext %109 : i32 to i64
    %111 = nvvm.read.ptx.sreg.tid.y : i32
    %112 = llvm.sext %111 : i32 to i64
    %113 = llvm.mul %108, %18 : i64
    %114 = llvm.mul %106, %18 : i64
    %115 = llvm.add %113, %112 : i64
    %116 = llvm.add %114, %110 : i64
    llvm.br ^bb1(%17, %15 : i64, f32)
  ^bb1(%117: i64, %118: f32):  // 2 preds: ^bb0, ^bb5
    %119 = llvm.icmp "slt" %117, %16 : i64
    llvm.cond_br %119, ^bb2, ^bb6
  ^bb2:  // pred: ^bb1
    %120 = llvm.add %117, %110 : i64
    %121 = llvm.add %117, %112 : i64
    %122 = llvm.extractvalue %104[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %123 = llvm.mlir.constant(16 : index) : i64
    %124 = llvm.mul %115, %123 overflow<nsw, nuw> : i64
    %125 = llvm.add %124, %120 overflow<nsw, nuw> : i64
    %126 = llvm.getelementptr inbounds|nuw %122[%125] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %127 = llvm.load %126 : !llvm.ptr -> f32
    %128 = llvm.extractvalue %89[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %129 = llvm.mlir.constant(32 : index) : i64
    %130 = llvm.mul %121, %129 overflow<nsw, nuw> : i64
    %131 = llvm.add %130, %116 overflow<nsw, nuw> : i64
    %132 = llvm.getelementptr inbounds|nuw %128[%131] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    %133 = llvm.load %132 : !llvm.ptr -> f32
    %134 = llvm.extractvalue %39[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %135 = llvm.mlir.constant(8 : index) : i64
    %136 = llvm.mul %112, %135 overflow<nsw, nuw> : i64
    %137 = llvm.add %136, %110 overflow<nsw, nuw> : i64
    %138 = llvm.getelementptr inbounds|nuw %134[%137] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    llvm.store %127, %138 : f32, !llvm.ptr<3>
    %139 = llvm.extractvalue %59[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %140 = llvm.mlir.constant(8 : index) : i64
    %141 = llvm.mul %112, %140 overflow<nsw, nuw> : i64
    %142 = llvm.add %141, %110 overflow<nsw, nuw> : i64
    %143 = llvm.getelementptr inbounds|nuw %139[%142] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    llvm.store %133, %143 : f32, !llvm.ptr<3>
    nvvm.barrier0
    llvm.br ^bb3(%17, %118 : i64, f32)
  ^bb3(%144: i64, %145: f32):  // 2 preds: ^bb2, ^bb4
    %146 = llvm.icmp "slt" %144, %18 : i64
    llvm.cond_br %146, ^bb4, ^bb5
  ^bb4:  // pred: ^bb3
    %147 = llvm.extractvalue %39[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %148 = llvm.mlir.constant(8 : index) : i64
    %149 = llvm.mul %112, %148 overflow<nsw, nuw> : i64
    %150 = llvm.add %149, %144 overflow<nsw, nuw> : i64
    %151 = llvm.getelementptr inbounds|nuw %147[%150] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    %152 = llvm.load %151 : !llvm.ptr<3> -> f32
    %153 = llvm.extractvalue %59[1] : !llvm.struct<(ptr<3>, ptr<3>, i64, array<2 x i64>, array<2 x i64>)> 
    %154 = llvm.mlir.constant(8 : index) : i64
    %155 = llvm.mul %144, %154 overflow<nsw, nuw> : i64
    %156 = llvm.add %155, %110 overflow<nsw, nuw> : i64
    %157 = llvm.getelementptr inbounds|nuw %153[%156] : (!llvm.ptr<3>, i64) -> !llvm.ptr<3>, f32
    %158 = llvm.load %157 : !llvm.ptr<3> -> f32
    %159 = llvm.fmul %152, %158 : f32
    %160 = llvm.fadd %159, %145 : f32
    %161 = llvm.add %144, %19 : i64
    llvm.br ^bb3(%161, %160 : i64, f32)
  ^bb5:  // pred: ^bb3
    nvvm.barrier0
    %162 = llvm.add %117, %18 : i64
    llvm.br ^bb1(%162, %145 : i64, f32)
  ^bb6:  // pred: ^bb1
    %163 = llvm.extractvalue %74[1] : !llvm.struct<(ptr, ptr, i64, array<2 x i64>, array<2 x i64>)> 
    %164 = llvm.mlir.constant(32 : index) : i64
    %165 = llvm.mul %115, %164 overflow<nsw, nuw> : i64
    %166 = llvm.add %165, %116 overflow<nsw, nuw> : i64
    %167 = llvm.getelementptr inbounds|nuw %163[%166] : (!llvm.ptr, i64) -> !llvm.ptr, f32
    llvm.store %118, %167 : f32, !llvm.ptr
    llvm.return
  }
}

