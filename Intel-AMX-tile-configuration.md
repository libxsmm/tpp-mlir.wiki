## Example input kernel
To illustrate TPP-MLIR's AMX tile configuration process, let's start with a high level input kernel:
```mlir
func.func @entry(%arg0: tensor<1024x1024xbf16>,
                 %arg1: tensor<1024x1024xbf16>,
                 %arg2: tensor<1024x1024xbf16>) -> tensor<1024x1024xbf16> {
  %0 = linalg.matmul ins(%arg0, %arg1 : tensor<1024x1024xbf16>, tensor<1024x1024xbf16>)
                     outs(%arg2 : tensor<1024x1024xbf16>) -> tensor<1024x1024xbf16>
  return %0 : tensor<1024x1024xbf16>
}
```

*NOTES*:
- The AMX configuration is currently supported for XSMM dialect's BRGEMM operation using VNNI format.
- Relevant transformation work only with `bf16`.
- The presented lowering steps are based on the `DefaultTppPasses` pipeline. Certain passes are omitted for brevity as they are not required for a simple GEMM kernel.

## Kernel preprocessing
First, tensor-level transformation are applied using the following passes:
```
tpp-opt -tpp-mapping -lower-packs-unpacks -cleanup
```
Then the kernel can be bufferized to lower the ops to memref abstraction:
```
tpp-opt -bufferize
```
The above transformations produces the following entry-point memref kernel:
```mlir
#map = affine_map<(d0) -> (d0 * 32)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3 floordiv 2, d2, d4)>
#map3 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
module {
  func.func @entry(%arg0: memref<1024x1024xbf16>, %arg1: memref<1024x1024xbf16>, %arg2: memref<1024x1024xbf16>) {
    // Block pack matrix A.
    %alloc = memref.alloc() {alignment = 64 : i64} : memref<32x32x32x32xbf16>
    scf.forall (%arg3, %arg4) in (32, 32) {
      %0 = affine.apply #map(%arg3)
      %1 = affine.apply #map(%arg4)
      %subview = memref.subview %arg0[%0, %1] [32, 32] [1, 1] : memref<1024x1024xbf16> to memref<32x32xbf16, strided<[1024, 1], offset: ?>>
      %subview_1 = memref.subview %alloc[%arg3, %arg4, 0, 0] [1, 1, 32, 32] [1, 1, 1, 1] : memref<32x32x32x32xbf16> to memref<32x32xbf16, strided<[32, 1], offset: ?>>
      linalg.copy ins(%subview : memref<32x32xbf16, strided<[1024, 1], offset: ?>>) outs(%subview_1 : memref<32x32xbf16, strided<[32, 1], offset: ?>>)
    }
    // Block pack plus VNNI pack matrix B.
    %alloc_0 = memref.alloc() {alignment = 64 : i64} : memref<32x32x16x32x2xbf16>
    scf.forall (%arg3, %arg4) in (32, 32) {
      %0 = affine.apply #map(%arg4)
      %1 = affine.apply #map(%arg3)
      %subview = memref.subview %arg1[%0, %1] [32, 32] [1, 1] : memref<1024x1024xbf16> to memref<32x32xbf16, strided<[1024, 1], offset: ?>>
      %subview_1 = memref.subview %alloc_0[%arg3, %arg4, 0, 0, 0] [1, 1, 16, 32, 2] [1, 1, 1, 1, 1] : memref<32x32x16x32x2xbf16> to memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>
      %expand_shape = memref.expand_shape %subview [[0, 1], [2]] output_shape [16, 2, 32] : memref<32x32xbf16, strided<[1024, 1], offset: ?>> into memref<16x2x32xbf16, strided<[2048, 1024, 1], offset: ?>>
      linalg.transpose ins(%expand_shape : memref<16x2x32xbf16, strided<[2048, 1024, 1], offset: ?>>) outs(%subview_1 : memref<16x32x2xbf16, strided<[64, 2, 1], offset: ?>>) permutation = [0, 2, 1] 
    }
    // BRGEMM in VNNI format.
    scf.forall (%arg3, %arg4) in (32, 32) {
      %0 = affine.apply #map(%arg3)
      %1 = affine.apply #map(%arg4)
      %subview = memref.subview %alloc[%arg3, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : memref<32x32x32x32xbf16> to memref<32x32x32xbf16, strided<[1024, 32, 1], offset: ?>>
      %subview_1 = memref.subview %alloc_0[%arg4, 0, 0, 0, 0] [1, 32, 16, 32, 2] [1, 1, 1, 1, 1] : memref<32x32x16x32x2xbf16> to memref<32x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>
      %subview_2 = memref.subview %arg2[%0, %1] [32, 32] [1, 1] : memref<1024x1024xbf16> to memref<32x32xbf16, strided<[1024, 1], offset: ?>>
      linalg.generic {indexing_maps = [#map1, #map2, #map3], iterator_types = ["reduction", "parallel", "parallel", "reduction", "reduction"]} ins(%subview, %subview_1 : memref<32x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, memref<32x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>) outs(%subview_2 : memref<32x32xbf16, strided<[1024, 1], offset: ?>>) {
      ^bb0(%in: bf16, %in_3: bf16, %out: bf16):
        %2 = arith.mulf %in, %in_3 : bf16
        %3 = arith.addf %out, %2 : bf16
        linalg.yield %3 : bf16
      }
    }
    // Cleanup temporary buffers.
    memref.dealloc %alloc : memref<32x32x32x32xbf16>
    memref.dealloc %alloc_0 : memref<32x32x16x32x2xbf16>
    return
  }
}
```

## Lowering to XSMM dialect
Next, the preprocessed memref-level kernel can be lowered into XSMM operations.

For better readability, a simpler input kernel with prepacked arguments is used:
```mlir
#map = affine_map<(d0) -> (d0 * 32)>
#map1 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d3)>
#map2 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d3 floordiv 2, d2, d4)>
#map3 = affine_map<(d0, d1, d2, d3, d4) -> (d1, d2)>
module {
  func.func @entry(%arg0: memref<32x32x32x32xbf16>, %arg1: memref<32x32x16x32x2xbf16>, %arg2: memref<1024x1024xbf16>) {
    scf.forall (%arg3, %arg4) in (32, 32) {
      %0 = affine.apply #map(%arg3)
      %1 = affine.apply #map(%arg4)
      %subview = memref.subview %arg0[%arg3, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : memref<32x32x32x32xbf16> to memref<32x32x32xbf16, strided<[1024, 32, 1], offset: ?>>
      %subview_1 = memref.subview %arg1[%arg4, 0, 0, 0, 0] [1, 32, 16, 32, 2] [1, 1, 1, 1, 1] : memref<32x32x16x32x2xbf16> to memref<32x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>
      %subview_2 = memref.subview %arg2[%0, %1] [32, 32] [1, 1] : memref<1024x1024xbf16> to memref<32x32xbf16, strided<[1024, 1], offset: ?>>
      linalg.generic {indexing_maps = [#map1, #map2, #map3], iterator_types = ["reduction", "parallel", "parallel", "reduction", "reduction"]} ins(%subview, %subview_1 : memref<32x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, memref<32x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>) outs(%subview_2 : memref<32x32xbf16, strided<[1024, 1], offset: ?>>) {
      ^bb0(%in: bf16, %in_3: bf16, %out: bf16):
        %2 = arith.mulf %in, %in_3 : bf16
        %3 = arith.addf %out, %2 : bf16
        linalg.yield %3 : bf16
      }
    }
    return
  }
}
```

The following passes can be applied to lower to XSMM and cleanup the IR:
```
tpp-opt -linalg-lowering -convert-forall-to-parallel
```
which produce:
```mlir
#map = affine_map<(d0) -> (d0 * 32)>
module {
  func.func @entry(%arg0: memref<32x32x32x32xbf16>, %arg1: memref<32x32x16x32x2xbf16>, %arg2: memref<1024x1024xbf16>) {
    %c32_i64 = arith.constant 32 : i64
    %c0 = arith.constant 0 : index
    %c32 = arith.constant 32 : index
    %c1 = arith.constant 1 : index
    scf.parallel (%arg3, %arg4) = (%c0, %c0) to (%c32, %c32) step (%c1, %c1) {
      %0 = affine.apply #map(%arg3)
      %1 = affine.apply #map(%arg4)
      %subview = memref.subview %arg0[%arg3, 0, 0, 0] [1, 32, 32, 32] [1, 1, 1, 1] : memref<32x32x32x32xbf16> to memref<32x32x32xbf16, strided<[1024, 32, 1], offset: ?>>
      %subview_0 = memref.subview %arg1[%arg4, 0, 0, 0, 0] [1, 32, 16, 32, 2] [1, 1, 1, 1, 1] : memref<32x32x16x32x2xbf16> to memref<32x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>
      %subview_1 = memref.subview %arg2[%0, %1] [32, 32] [1, 1] : memref<1024x1024xbf16> to memref<32x32xbf16, strided<[1024, 1], offset: ?>>
      %2 = xsmm.brgemm.dispatch [32, 32, 32, 32, 32, 1024, 1024, 1024] flags = (vnni_b) data_type = bf16
      xsmm.brgemm(data_type = bf16, %2, %subview, %subview_0, %subview_1, %c32_i64) : (i64, memref<32x32x32xbf16, strided<[1024, 32, 1], offset: ?>>, memref<32x16x32x2xbf16, strided<[1024, 64, 2, 1], offset: ?>>, memref<32x32xbf16, strided<[1024, 1], offset: ?>>, i64) -> ()
      scf.reduce 
    }
    return
  }
}
```

## Generating AMX configuration
The AMX configuration can now be added to the above kernel containing XSMM operations.
*NOTE*:
