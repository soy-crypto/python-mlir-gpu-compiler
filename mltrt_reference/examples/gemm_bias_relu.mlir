func.func @forward(%arg0: memref<16x32xf32>, %arg1: memref<32x8xf32>, %arg2: memref<8xf32>, %out: memref<16x8xf32> {tilegpu.noalias}) {
  %zero = arith.constant 0.0 : f32
  %tmp0 = memref.alloc() : memref<16x8xf32>
  linalg.fill ins(%zero : f32) outs(%tmp0 : memref<16x8xf32>)
  linalg.matmul ins(%arg0, %arg1 : memref<16x32xf32>, memref<32x8xf32>) outs(%tmp0 : memref<16x8xf32>)
  %tmp1 = memref.alloc() : memref<16x8xf32>
  linalg.generic {
    indexing_maps = [affine_map<(i, j) -> (i, j)>, affine_map<(i, j) -> (j)>, affine_map<(i, j) -> (i, j)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%tmp0, %arg2 : memref<16x8xf32>, memref<8xf32>)
    outs(%tmp1 : memref<16x8xf32>) {
  ^bb0(%x: f32, %b: f32, %old: f32):
    %y = arith.addf %x, %b : f32
    linalg.yield %y : f32
  }
  linalg.generic {
    indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
    iterator_types = ["parallel", "parallel"]
  } ins(%tmp1 : memref<16x8xf32>) outs(%out : memref<16x8xf32>) {
  ^bb0(%x: f32, %old: f32):
    %y = arith.maximumf %x, %zero : f32
    linalg.yield %y : f32
  }
  memref.dealloc %tmp0 : memref<16x8xf32>
  memref.dealloc %tmp1 : memref<16x8xf32>
  return
}
