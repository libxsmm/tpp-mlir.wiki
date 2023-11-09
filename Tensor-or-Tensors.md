In order to allow for nested `linalg.generic` operations, we need tensor of tensors, or `tensor<N x M x tensor<I x J x f32>>`, with `N` and `M` the _outer_ dimensions and `I` and `J` the _inner_ dimensions.

This can be the same as `tensor<N x M x I x J x f32>`, but it doesn't always have to be. Given that tensors don't have representational guarantees (ie. contiguous in memory), there's no requirement to the element types to be so (ex. `encoding`). For example, you could have an outer sparse tensor of inner dense tensors or vice-versa. However, if all dimensions are _dense_, then they are equivalent. This will be important when we map to `memref` of `memref`s.

## Motivation

This example is motivated by the [nested linalg](https://github.com/plaidml/tpp-mlir/wiki/Linalg-Generic-Nesting) example. Basically, we want to allow `linalg.generic`s inside `linalg.generic`s to help with non-perfectly nested fusion (ex. GEMM + EW).

This allows us to _tile_ a `linalg.generic` and still hold an _outer_ `linalg.generic`, which can be tiled and fused on its own, recursively. We can represent a lot of very complex patterns this way, but keeping the tiling and fusing logic simple, since they don't need to worry about the order of the outer dimensions or the dimensionality of the inner dimensions.

But to start the work, we need a simpler example, for instance, a perfectly nested linalg generic that is _tiled_ into a nested `linalg.generic`.

Original:
```mlir
  // GEMM maps
  #map = affine_map<(d0, d1, d2) -> (d0, d2)>
  #map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
  #map2 = affine_map<(d0, d1, d2) -> (d0, d1)>

  // 2D tensors
  func.func @entry(%arg0: tensor<256x1024xf32>) -> tensor<256x1024xf32> {

    // Constant weight
    %cst = arith.constant dense<1.000000e+00> : tensor<1024x1024xf32>

    // Zero accumulation
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<256x1024xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<256x1024xf32>) -> tensor<256x1024xf32>

    // GEMM on scalar elements
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %cst : tensor<256x1024xf32>, tensor<1024x1024xf32>) outs(%1 : tensor<256x1024xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %3 = arith.mulf %in, %in_1 : f32
      %4 = arith.addf %out, %3 : f32
      linalg.yield %4 : f32
    } -> tensor<256x1024xf32>

    return %2 : tensor<256x1024xf32>
  }
```

Packed:
```mlir
  // GEMM maps for 4D packed tensors
  #map = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d2, d3, d5)>
  #map1 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d1, d2, d5, d4)>
  #map2 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d4)>

  // 4D tensors
  func.func @entry(%arg0: tensor<4x16x64x64xf32>) -> tensor<4x16x64x64xf32> {

    // Constant 4D weight
    %cst = arith.constant dense<1.000000e+00> : tensor<16x16x64x64xf32>

    // Zero 4D accumulation
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4x16x64x64xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<4x16x64x64xf32>) -> tensor<4x16x64x64xf32>

    // Perfectly nested 4D GEMM (ready for tiling)
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction", "parallel", "parallel", "reduction"]} ins(%arg0, %cst : tensor<4x16x64x64xf32>, tensor<16x16x64x64xf32>) outs(%1 : tensor<4x16x64x64xf32>) {
    ^bb0(%in: f32, %in_1: f32, %out: f32):
      %3 = arith.mulf %in, %in_1 : f32
      %4 = arith.addf %out, %3 : f32
      linalg.yield %4 : f32
    } -> tensor<4x16x64x64xf32>

    return %2 : tensor<4x16x64x64xf32>
  }
```

Tensors of tensors:
```mlir
  // GEMM maps (note, exactly the same as 2D)
  #map = affine_map<(d0, d1, d2) -> (d0, d2)>
  #map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
  #map2 = affine_map<(d0, d1, d2) -> (d0, d1)>

  // 2D tensors (of tensors)
  func.func @entry(%arg0: tensor<4x8x tensor<32x32xf32>>) -> tensor<4x8x tensor<32x32xf32>> {
    // Constant weight "2D"
    %cst = arith.constant dense<0.000000e+00> : tensor<8x8x tensor<32x32xf32>>

    // Zero accumulation "2D"
    %0 = tensor.empty() : tensor<4x8x tensor<32x32xf32>>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<4x8x tensor<32x32xf32>>) -> tensor<4x8x tensor<32x32xf32>>

    // GEMM on tensor elements (still "2D")
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %arg1 : tensor<4x8x tensor<32x32xf32>>, tensor<8x8x tensor<32x32xf32>>) outs(%1 : tensor<4x8x tensor<32x32xf32>>) {
    ^bb0(%in: tensor<32x32xf32>, %in_1: tensor<32x32xf32>, %out: tensor<32x32xf32>):

      // Tile GEMM 2D (equivalent to linagl.generic, but let's use matmul for simplicity)
      %3 = linalg.matmul ins(%in, %in_1: tensor<32x32xf32>, tensor<32x32xf32>) outs(%out: tensor<32x32xf32>) : tensor<32x32xf32>
      linalg.yield %3 : tensor<32x32xf32>
    } -> tensor<4x8x tensor<32x32xf32>>

    return %2 : tensor<4x8x tensor<32x32xf32>>
  }
}
```

## Tiling a Tensor of Tensor

TODO

## Steps to have tensors are a valid element type

WIP: https://github.com/rengolin/llvm-project/tree/tensor-of-tensors

### Constants

* Recursive attribute parsing
  * Dense splat is the simple case
  * Dense non-splat needs to assume contiguous (`<MxNxIxJ> == <MxNx<IxJ>>`)
  * Forbid `encoding`, sparse, etc. for now
  * Final type must be outer type

### Linalg operations

* `linalg.fill` needs to have the same semantics as constant attributes above
* `linalg.yield` needs to understand non-scalar types versus `linalg.generic` final return type