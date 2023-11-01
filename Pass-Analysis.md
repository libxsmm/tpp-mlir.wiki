This document runs a simple GEMM and MLP kernel through the compiler and shows the main passes and what do they do, and what is expected that they do.

The example IR in the analysis will show MLP code. The GEMM code is assumed identical (minus add/relu) unless specified.

# Input IR

## GEMM

We're looking at a simple 2-layer GEMM kernel of 256x128 -> 256x256 -> 256x512.

From the build directory, call:
`$ ninja && ./bin/mlir-gen`

This generates:

```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
module {
  func.func @entry(%arg0: tensor<256x128xf32>) -> tensor<256x512xf32> {

    // WEIGHT 1
    %cst = arith.constant dense<1.000000e+00> : tensor<128x256xf32>

    // BUFFER 1
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<256x256xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<256x256xf32>) -> tensor<256x256xf32>

    // GEMM 1
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %cst : tensor<256x128xf32>, tensor<128x256xf32>) outs(%1 : tensor<256x256xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %6 = arith.mulf %in, %in_3 : f32
      %7 = arith.addf %out, %6 : f32
      linalg.yield %7 : f32
    } -> tensor<256x256xf32>

    // WEIGHT 2
    %cst_1 = arith.constant dense<1.000000e+00> : tensor<256x512xf32>

    // BUFFER 2
    %cst_2 = arith.constant 0.000000e+00 : f32
    %3 = tensor.empty() : tensor<256x512xf32>
    %4 = linalg.fill ins(%cst_2 : f32) outs(%3 : tensor<256x512xf32>) -> tensor<256x512xf32>

    // GEMM 2
    %5 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%2, %cst_1 : tensor<256x256xf32>, tensor<256x512xf32>) outs(%4 : tensor<256x512xf32>) {
    ^bb0(%in: f32, %in_3: f32, %out: f32):
      %6 = arith.mulf %in, %in_3 : f32
      %7 = arith.addf %out, %6 : f32
      linalg.yield %7 : f32
    } -> tensor<256x512xf32>

    // RETURN
    return %5 : tensor<256x512xf32>
  }
}
```

## MLP

We're looking at a simple 2-layer GEMM+ADD+RELU kernel of 256x128 -> 256x256 -> 256x512.

From the build directory, call:
`$ ninja && ./bin/mlir-gen --bias --relu`

This generates:

```mlir
#map = affine_map<(d0, d1, d2) -> (d0, d2)>
#map1 = affine_map<(d0, d1, d2) -> (d2, d1)>
#map2 = affine_map<(d0, d1, d2) -> (d0, d1)>
#map3 = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @entry(%arg0: tensor<256x128xf32>) -> tensor<256x512xf32> {

    // WEIGHT + BIAS 1
    %cst = arith.constant dense<1.000000e+00> : tensor<128x256xf32>
    %cst_0 = arith.constant dense<1.000000e+00> : tensor<256x256xf32>

    // BUFFER 1
    %cst_1 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<256x256xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<256x256xf32>) -> tensor<256x256xf32>

    // GEMM 1
    %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%arg0, %cst : tensor<256x128xf32>, tensor<128x256xf32>) outs(%1 : tensor<256x256xf32>) {
    ^bb0(%in: f32, %in_7: f32, %out: f32):
      %10 = arith.mulf %in, %in_7 : f32
      %11 = arith.addf %out, %10 : f32
      linalg.yield %11 : f32
    } -> tensor<256x256xf32>

    // BIAS ADD 1
    %3 = linalg.generic {indexing_maps = [#map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%cst_0 : tensor<256x256xf32>) outs(%2 : tensor<256x256xf32>) {
    ^bb0(%in: f32, %out: f32):
      %10 = arith.addf %in, %out : f32
      linalg.yield %10 : f32
    } -> tensor<256x256xf32>

    // RELU 1
    %cst_2 = arith.constant 0.000000e+00 : f32
    %4 = linalg.generic {indexing_maps = [#map3], iterator_types = ["parallel", "parallel"]} outs(%3 : tensor<256x256xf32>) {
    ^bb0(%out: f32):
      %10 = arith.maximumf %out, %cst_2 : f32
      linalg.yield %10 : f32
    } -> tensor<256x256xf32>

    // WEIGHT + BIAS 2
    %cst_3 = arith.constant dense<1.000000e+00> : tensor<256x512xf32>
    %cst_4 = arith.constant dense<1.000000e+00> : tensor<256x512xf32>

    // BUFFER 2
    %cst_5 = arith.constant 0.000000e+00 : f32
    %5 = tensor.empty() : tensor<256x512xf32>
    %6 = linalg.fill ins(%cst_5 : f32) outs(%5 : tensor<256x512xf32>) -> tensor<256x512xf32>

    // GEMM 2
    %7 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "reduction"]} ins(%4, %cst_3 : tensor<256x256xf32>, tensor<256x512xf32>) outs(%6 : tensor<256x512xf32>) {
    ^bb0(%in: f32, %in_7: f32, %out: f32):
      %10 = arith.mulf %in, %in_7 : f32
      %11 = arith.addf %out, %10 : f32
      linalg.yield %11 : f32
    } -> tensor<256x512xf32>

    // BIAS ADD 2
    %8 = linalg.generic {indexing_maps = [#map3, #map3], iterator_types = ["parallel", "parallel"]} ins(%cst_4 : tensor<256x512xf32>) outs(%7 : tensor<256x512xf32>) {
    ^bb0(%in: f32, %out: f32):
      %10 = arith.addf %in, %out : f32
      linalg.yield %10 : f32
    } -> tensor<256x512xf32>

    // RELU 2
    %cst_6 = arith.constant 0.000000e+00 : f32
    %9 = linalg.generic {indexing_maps = [#map3], iterator_types = ["parallel", "parallel"]} outs(%8 : tensor<256x512xf32>) {
    ^bb0(%out: f32):
      %10 = arith.maximumf %out, %cst_6 : f32
      linalg.yield %10 : f32
    } -> tensor<256x512xf32>

    // RETURN
    return %9 : tensor<256x512xf32>
  }
}
```

# Compiler Passes

To look at the compiler passes and their output, just pipe the IR above through:

`$ ./bin/mlir-gen | ./bin/tpp-opt --default-tpp-passes --mlir-print-ir-after-all 2>&1 | less`

or

`$ ./bin/mlir-gen --bias --relu | ./bin/tpp-opt --default-tpp-passes --mlir-print-ir-after-all 2>&1 | less`

# Analysis

## Input

Both models use a single input, returning a single output, all weights and biases are constants (inference).
Each GEMM creates a new buffer (C matrix) and fills it with zeroes.
The MLP model reuses the same output buffer to to bias add and ReLU in-place.
The final GEMM allocated buffer is returned as the output.

## Pack Matmul

As expected, `pack-matmul` generates 3 packs (input, weight, buffer) and one unpack (GEMM result) for each layer.

```mlir
  %2 = tensor.empty() : tensor<8x4x32x32xf32>
  %pack = tensor.pack %arg0 inner_dims_pos = [0, 1] inner_tiles = [32, 32] into %2 : tensor<256x128xf32> -> tensor<8x4x32x32xf32>
  %3 = tensor.empty() : tensor<8x4x32x32xf32>
  %pack_3 = tensor.pack %cst_0 outer_dims_perm = [1, 0] inner_dims_pos = [0, 1] inner_tiles = [32, 32] into %3 : tensor<128x256xf32> -> tensor<8x4x32x32xf32>
  %4 = tensor.empty() : tensor<8x8x32x32xf32>
  %pack_4 = tensor.pack %1 inner_dims_pos = [0, 1] inner_tiles = [32, 32] into %4 : tensor<256x256xf32> -> tensor<8x8x32x32xf32>
  %5 = linalg.generic ... ins(%pack, %pack_3 : tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) outs(%pack_4 : tensor<8x8x32x32xf32>)
  %unpack = tensor.unpack %5 inner_dims_pos = [0, 1] inner_tiles = [32, 32] into %1 : tensor<8x8x32x32xf32> -> tensor<256x256xf32>

  // Add, Relu on original shapes 256x256 ...

  // Original shape tensor.empty for the next layer
```

## Constant Fold Pack

As expected, because the constants are splat, the "constant folding" is just a "constant reshape", so we get:

```mlir
  // Original
  %cst = arith.constant dense<1.000000e+00> : tensor<256x512xf32>

  // Reshaped
  %cst = arith.constant dense<1.000000e+00> : tensor<16x8x32x32xf32>
```
The buffer allocation is also "constant folded", even if it isn't a constant per se, it's initialized with zeroes, so can be "constant reshaped":

```mlir
    %4 = tensor.empty() : tensor<8x8x32x32xf32>
    %5 = linalg.fill ins(%cst_6 : f32) outs(%4 : tensor<8x8x32x32xf32>) -> tensor<8x8x32x32xf32>
```

## Simplify Pack

In the MLP model, it propagates the packed shape through the following element-wise ops.
On the GEMM-only kernel, it fuses the `unpack` with the next layer's `pack` directly.

```mlir
  // GEMM on packed shapes, 
  %3 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d2, d3, d5)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d1, d2, d5, d4)>, affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d3, d4)>], iterator_types = ["parallel", "parallel", "reduction", "parallel", "parallel", "reduction"]} ins(%pack, %cst_1 : tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) outs(%2 : tensor<8x8x32x32xf32>) {
  ^bb0(%in: f32, %in_4: f32, %out: f32):
    %13 = arith.mulf %in, %in_4 : f32
    %14 = arith.addf %out, %13 : f32
    linalg.yield %14 : f32
  } -> tensor<8x8x32x32xf32>
  // No more tensor.unpack

  // Bias Add on the packed shape
  %4 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%cst_2 : tensor<8x8x32x32xf32>) outs(%3 : tensor<8x8x32x32xf32>) {
  ^bb0(%in: f32, %out: f32):
    %13 = arith.addf %in, %out : f32
    linalg.yield %13 : f32
  } -> tensor<8x8x32x32xf32>

  // ReLU on the packed shape
  %5 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} outs(%4 : tensor<8x8x32x32xf32>) {
  ^bb0(%out: f32):
    %13 = arith.maximumf %out, %cst_3 : f32
    linalg.yield %13 : f32
  } -> tensor<8x8x32x32xf32>

  // Next GEMM takes the packed shape %5 directly
  %10 = linalg.generic ... ins(%5, %cst : tensor<8x8x32x32xf32>, tensor<16x8x32x32xf32>) outs(%9 : tensor<8x16x32x32xf32>)
```

