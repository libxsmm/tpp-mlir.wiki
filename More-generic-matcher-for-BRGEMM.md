
`[I][i][J][j] += [I][i][K][k] * [K][k][J][j]`

BRGEMM on:

`[..][i][..][j] += [..][i][K][k] * [K][k][..][j]`

`batch = K`

`lda = 1`

`ldb = J * j`

`ldc = J * j` 

`m = i`

`n = j`

`k = small k`

Parallelize on the "others" parallel dimensions.


```
#map = affine_map<(d0, d1, d2, d5, d3, d4) -> (d0, d1, d2, d5)>
#map1 = affine_map<(d0, d1, d2, d5, d3, d4) -> (d2, d5, d3, d4)>
#map2 = affine_map<(d0, d1, d2, d5, d3, d4) -> (d0, d1, d3, d4)>

#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

func.func @test(%arg2: tensor<64x32x16x32xf32>) -> tensor<64x32x8x64xf32> {
 %cst_3 = arith.constant dense<1.0> : tensor<16x32x8x64xf32>
 %0 = tensor.empty() : tensor<64x32x8x64xf32>
 %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<64x32x8x64xf32>) -> tensor<64x32x8x64xf32>
 %2 = linalg.generic {
  indexing_maps = [#map, #map1, #map2], 
  iterator_types = ["parallel", "parallel", "reduction", "reduction", "parallel", "parallel"]} 
  ins(%arg2, %cst_3 : tensor<64x32x16x32xf32>, tensor<16x32x8x64xf32>) outs(%1 : tensor<64x32x8x64xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %23 = arith.mulf %in, %in_8 : f32
      %24 = arith.addf %out, %23 : f32
      linalg.yield %24 : f32
  } -> tensor<64x32x8x64xf32>
  %3 = linalg.generic {
    indexing_maps = [#map3, #map3, #map3],
    iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
    ins(%arg1, %cst4: tensor<64x32x8x64xf32>) outs(%1: tensor<64x32x8x64xf32>) {
      ^bb0(%in_0: f32, %in_1: f32, %out: f32):
        %25 = arith.addf %in_0, %in_1 : f32
        linalg.yield %25 : f32
  } -> tensor<64x32x8x64xf32>
  return %3 : tensor<64x32x8x64xf32>
}
```