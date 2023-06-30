# To clarify before DPS move

1. Do we plan to have a custom bufferization? Or do we rely on the one-shot one? If we use DPS, we already commit to a bufferization strategy at the tensor level; thus, we may remove our entire bufferization pass. It is unclear what kind of benefit it may bring.

2. Properly define what `outs` means for TPPs.

```
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

%6 = tensor.empty() : tensor<64x32x8x64xf32>
%7 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_8, %cst_6 : tensor<64x32x8x64xf32>, tensor<64x32x8x64xf32>) outs(%6 : tensor<64x32x8x64xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %46 = arith.mulf %in, %in_21 : f32
      linalg.yield %46 : f32
} -> tensor<64x32x8x64xf32>
```

This pattern is fairly recurrent in Linalg. If we assume to have TPP is DPS we could convert the op as:

```
%6 = tensor.empty() : tensor<64x32x8x64xf32>
%7 = tpp.add ins(%expanded_8, %cst : tensor<64x32x8x64xf32>, tensor<64x32x8x64xf32>) outs(%6 : tensor<64x32x8x64xf32>)
```

And the bufferize over `%6`:

```
%6 = memref.alloc() : tensor<64x32x8x64xf32>
%7 = tpp.add ins(%expanded_8, %cst : memref<64x32x8x64xf32>, memref<64x32x8x64xf32>) outs(%6 : memref<64x32x8x64xf32>)
```

This is not optimal. As a solution we could "canonicalize" the linalg IR to drop unused output, and use `%expanded_8` as a destination.

# Move to DPS

If we move to DPS here the todo list:
1. update parser and printer (https://github.com/plaidml/tpp-mlir/blob/2f8937366774f10bd5e3a423ba21f6fa62cebbcb/lib/TPP/Dialect/Tpp/TppOps.cpp#L45) and (https://github.com/plaidml/tpp-mlir/blob/2f8937366774f10bd5e3a423ba21f6fa62cebbcb/lib/TPP/Dialect/Tpp/TppOps.cpp#L118). We may want to use custom assembly and remove the C++ code.
2. Update the tensor builder in TPP and align with with the Memref builder (https://github.com/plaidml/tpp-mlir/blob/2f8937366774f10bd5e3a423ba21f6fa62cebbcb/lib/TPP/Dialect/Tpp/TppOps.cpp#L146)
3. Update matchers in TppUtils (i.e., `isIdentityOp`, `isTppUnary` and `isTppBinary`)
4. Update the pass `ConvertLinalgToTpp.cpp`
5. Update tests:
```
  TPP_OPT :: BF16/brgemm-vnni.mlir
  TPP_OPT :: BF16/matmul-vnni.mlir
  TPP_OPT :: Conversion/LinalgToTpp/linalg-to-tpp-tensor.mlir
  TPP_OPT :: Dialect/Tpp/tpp-ops-tensor.mlir
  TPP_OPT :: Integration/matmul_64x64x64.mlir
  TPP_OPT :: Integration/mlp-fp32-1layer-512.mlir
  TPP_OPT :: Integration/pack-unpack-conversion.mlir
  TPP_OPT :: Integration/packed-convolution.mlir
  TPP_OPT :: Integration/packed-matmul.mlir
  TPP_OPT :: Models/mobilenet-without-batchnorm.mlir
  TPP_OPT :: Models/multi-head-attention.mlir
  TPP_OPT :: Models/resnet50-bottleneck-block.mlir
  TPP_OPT :: Models/resnet50v1.mlir
  TPP_OPT :: Passes/DefaultPipeline/linalg-tensor.mlir
  TPP_OPT :: Passes/DefaultPipeline/tpp-conversion.mlir
  TPP_OPT :: Passes/DefaultPipeline/tpp-mapping.mlir
  TPP_OPT :: Passes/DefaultPipeline/tpp-to-loops.mlir
  TPP_OPT :: Passes/DefaultPipeline/vnni.mlir
  TPP_OPT :: Passes/pass-combine-tpp.mlir
  TPP_OPT :: Passes/pass-map-to-brgemm.mlir
```