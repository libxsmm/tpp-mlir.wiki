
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
%0 = tensor.empty() : tensor<64x32x8x64xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<64x32x8x64xf32>) -> tensor<64x32x8x64xf32>
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction", "parallel", "parallel"]} ins(%arg2, %cst_3 : tensor<64x32x512xf32>, tensor<512x8x64xf32>) outs(%1 : tensor<64x32x8x64xf32>) {
    ^bb0(%in: f32, %in_8: f32, %out: f32):
      %23 = arith.mulf %in, %in_8 : f32
      %24 = arith.addf %out, %23 : f32
      linalg.yield %24 : f32
    } -> tensor<64x32x8x64xf32>
```