We have an [explosion](https://github.com/llvm/llvm-project/blob/main/mlir/python/mlir/dialects/linalg/opdsl/ops/core_named_ops.py) of `matmul` variants in opDSL and we want to common them up with a single syntax for all three matmul variants.

Previous [discussion](https://discourse.llvm.org/t/rfc-linalg-opdsl-constant-list-attribute-definition/80149) has led to the fact that opDSL isn't powerful enough to represent this, so we have to move them to table-gen.

## Goals

1. To add syntax to `matmul` without changing any of the existing syntax expectations for current usage. `matmul` is still just `matmul`.
2. To expose permutations and broadcast semantics on the three matmul variations: `matmul`, `batch_matmul` and `batch_reduce_matmul`.

### Non-Goals

1. To change how we use these matmul variations, including their transposed versions.
2. To remove their transposed versions from the dialect now. (we can do it later on a different RFC).
3. To replace matmul with a generic contraction operation that is far too complex to design and agree upon in the same time frame.

## Syntax

As discussed in the [RFC](https://discourse.llvm.org/t/rfc-linalg-opdsl-constant-list-attribute-definition/80149), the [document](./Linalg-Dialect-Wish-list) we wrote and again on the [PR](https://github.com/llvm/llvm-project/pull/104783), we should use affine maps for both transpose and broadcast.

Here are some variations:

```mlir
  // No maps still _must_ continue to work
  // This means (m, k) x (k, n) -> (m, n)
  %0 = linalg.matmul
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>

  // Fully exposed maps can still work, even if same semantics
  %0 = linalg.matmul
              indexing_maps = [
                       affine_map<(d0, d1, d2) -> (d0, d2)>, // m, k
                       affine_map<(d0, d1, d2) -> (d2, d1)>, // k, n
                       affine_map<(d0, d1, d2) -> (d0, d1)>  // m, n
              ]
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>

  // Fully exposed maps work on transposes, but require the rest to also be explicit,
  // because `indexing_maps` is a list
  %0 = linalg.matmul
              indexing_maps = [ 
                       affine_map<(d0, d1, d2) -> (d0, d2)>, // m, k
                       affine_map<(d0, d1, d2) -> (d1, d2)>, // n, k (transposed B)
                       affine_map<(d0, d1, d2) -> (d0, d1)>  // m, n
              ]
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>

  // It also works when you have multiple cases
  %0 = linalg.matmul
              indexing_maps = [ 
                       affine_map<(d0, d1, d2) -> (d0)>,     // m, m (broadcast column)
                       affine_map<(d0, d1, d2) -> (d1, d2)>, // n, k (transposed B)
                       affine_map<(d0, d1, d2) -> (d0, d1)>  // m, n
              ]
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>

  // We could try to create a _"null map"_ that means "default behaviour".
  // This is fragile as we need a clear definition of default behaviour for all cases
  %0 = linalg.matmul
              indexing_maps = [ 
                                                         <>, // m, k (default behaviour)
                       affine_map<(d0, d1, d2) -> (d1, d2)>, // n, k (transposed B)
                                                         <>  // m, n (default behaviour)
              ]
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>

  // We could try naming the maps. Makes it easier to only have one "overriding" map.
  %0 = linalg.matmul
              map_b = affine_map<(d0, d1, d2) -> (d1, d2)> // n, k (transposed B)
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>

  // Could be cumbersome when having multiple maps
  %0 = linalg.matmul
              map_a = affine_map<(d0, d1, d2) -> (d0)>,     // m, m (broadcast column)
              map_b = affine_map<(d0, d1, d2) -> (d1, d2)> // n, k (transposed B)
              ins(%a, %b: tensor<>, tensor<>)
              outs (%c: tensor<>) : tensor<>
```

## Discussion

There are three variants above that could work, we need to pick one and stick with it.

1. Indexing maps are either fully _off_ (default behaviour) or fully _on_ (all maps explicit, even if all but one are changed).
2. Indexing maps are still a list, but we have a "null element" that represents the default behaviour (purely syntactic sugar).
3. Indexing maps are _named_ and only those that are _different_ from the default behaviour need to be explicit.

Any of the three solutions _must_ still abide by the Goals and Non-Goals above.