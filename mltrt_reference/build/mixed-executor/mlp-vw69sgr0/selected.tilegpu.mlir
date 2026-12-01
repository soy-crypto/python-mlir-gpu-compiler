func.func @gemm(%A: memref<8x16xf32>, %B: memref<16x32xf32>, %C: memref<8x32xf32>) {
  "tilegpu.gemm"(%A, %B, %C) <{tile = array<i64: 8, 8>, epilogue = "none"}> : (memref<8x16xf32>, memref<16x32xf32>, memref<8x32xf32>) -> ()
  return
}
