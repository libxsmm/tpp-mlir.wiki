# Blocking on `vector` ops - i.e. converting outer dims to loops on `vector` dialect

### Rationale

Two-fold crux:

1. **Tiling on `linalg` is great ... _if_ your pipeline goes through `linalg`**

2. **`linalg`-level decision making, e.g. re. tiling, should be agnostic to low-level hardware considerations**

Re. 1., not all paths to `vector` go through `linalg` (e.g. coming out of Triton or in non-tensor compilers that want vectorized code). As such, vector ops might not yet be wrapped up in the appropriate loop structure, e.g. in terms of register blocking. Such loop structure can be crucial for the performance of compiler-generated microkernels (e.g., see this repo).

Re. 2., tiling at the `linalg`-on-`tensor` level is concerned with higher-level considerations such as the memory hierarchy. In order to separate concerns, we should allow the `vector` part of the pipeline to make decisions which account for, e.g., register sizes/instruction widths and number of registers, so that it can control, e.g., register spilling. Instead of being forced to unroll outer dims, allowing the intermediary step of converting to loops also allows us to exercise control over, e.g., code bloat at the `vector` level.

### Context

Upstream has previously declared that tiling on vector ops is inappropriate, paraphrased as  "you should do _that_ on linalg" [[0]](https://discourse.llvm.org/t/rfc-vector-distribution-for-cpu-convert-vector-to-physical-register-size-vector/79260) [[1]](https://discourse.llvm.org/t/is-there-any-chance-to-extend-tilinginterface-to-operations-in-arith-vector-dialect/79406).

### Limitations of status quo

Currently, when the `linalg`-level part of the pipeline finishes, right before "vectorization", the IR it has produced must be such that ops (operating on tensors) can only be unrolled (after `vector`-level linearization). This implies that this upper part of the pipeline must already know about which size of tensors (unrolled as vectors) will fit in registers. This is something that might not be known in that part of the pipeline (e.g. we get handed some Triton code that is not intended for our hardware) or we want the upper part of our pipeline to be agnostic to hardware specifics so that the lower-down different-hardware-version-aware part of the pipeline can be wholly concerned with getting the final loops right (which, e.g., might be different across SIMD generations).

---
## Motivating IR examples

TODO

---
## Potential solutions (and their pros and cons)

### 

### 1. Implement `TilingInterface` on relevant `vector` ops

### 2. New `RegisterBlockingInterface` to implement on relevant `vector` ops

### 3. New "reroll" transform (to lift unrolled vector instruction sequences to a loop)

Pros
* a
* b

Cons
* c
* d


---

## Solution 1 - re-implement tiling for `vector` dialect ops

That is, just reimplement tiling for the blocking that we care about.

## Solution 2 - External Model for TilingInterface on vector ops that are registered and attached by downstream `mlir-opt`-equivalent

Use the `addExtension` and `attachInterface` functionality to "late bind" a `TilingInterface` implementation for the `vector` ops that we care about. This has the following advantages over Solution 1:

1. Do not reimplement tiling logic
2. much less code to implement
3. No custom transforms, just enabling of upstream transforms
    - corollary is that `tileUsingSCF`/`tileUsingFor` is more likely to "commute" as we move it up and down the pipeline
4. clear path to upstreaming code

Here's a upstream example, for `tensor.pad`:

https://github.com/llvm/llvm-project/blob/9d487050a144b895950a6fd48b993513a714e69d/mlir/lib/Dialect/Tensor/IR/TensorTilingInterfaceImpl.cpp#L308-L311

The only place this function is called is

https://github.com/llvm/llvm-project/blob/fb29f19fdb0b2b3c8c87cc767482d941818e92a8/mlir/include/mlir/InitAllDialects.h#L190

Concretely, we would implement the "external model", i.e. a  VectorContractTiling struct, for vector.contract in `tpp-mlir` and do its attaching and registration right after the registerAllDialects(...) call in `tpp-opt`.

### Potential hitch: "making promises" - Not an issue in prototype

Upon dialect initialization, the `Dialect::initialize()` function "makes promises" regarding which ops impl which interfaces. Here is `TensorDialect` promising that `tensor::PadOp` has the `TilingInterface`: https://github.com/llvm/llvm-project/blob/15c2d1b328433d2c26327e072059c8960469d378/mlir/lib/Dialect/Tensor/IR/TensorDialect.cpp#L66
 
If this is crucial, then the above scheme is unlikely to work (as-is at least). The relevant method `declarePromisedInterfaces` appears to be a public and normally invoked during `registerAllDialects(...)`. Maybe we can make `TensorDialect` "make the promise" after the register call. Maybe.

*Update*: this does not seem necessary. Can get to calls on my downstream external model impl of TilingInterface attached downstream to vector.contract.

### Hitch #2: changes to `tileUsingSCF`

There is at least one stage in `tileUsingSCF` which presumes its operating on tensors. We would need to change the following:

https://github.com/llvm/llvm-project/blob/1c6cecdbdd2470292ce0b508922d807e3100f85c/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L1048

https://github.com/llvm/llvm-project/blob/1c6cecdbdd2470292ce0b508922d807e3100f85c/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L575



_Solution_: Just pull the following up and in front of the `getOrCreateDestinations` in `createInitialTensorsForTiling`: https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Tensor/IR/TensorOps.cpp#L84-L87

The following snag is also solved by making vector.contract implement DestinationStyleOpInterface:
https://github.com/llvm/llvm-project/blob/ba9bd22e1b535a1669e3918fa77f6edaf6851d9a/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L382

The main blocker is that SCF's tiling driver assumes that when it operates on value producing ops, those values produced are tensors. As such it only inserts `tensor.insert_slice` ops while we need it to insert `vector.insert_strided_slice` ops: https://github.com/llvm/llvm-project/blob/da6d5fa79a558b66c281bed3f5ce848a69a65208/mlir/lib/Dialect/SCF/Transforms/TileUsingInterface.cpp#L448

### Hitch #3: vector's subview/extract_slice equivalent does not support dynamic offsets

`vector.extract_strided_slice` assumes offsets (and sizes and strides) can be provided as attributes (i.e. statically at compile time). The TilingInterface assumes that tiling works through increasing the offsets dynamically along the specified dimension(s). See here:
https://github.com/llvm/llvm-project/blob/b2aba39001f6909965c4a9af47969e83717601c0/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td#L1239

### Upstreaming considerations

This approach would allow us to demonstrate a use case/lowering path not going through linalg which needs the tiling - whilst using the upstream transforms - and the code that we end up with is essentially the code that would go upstream (were our approach to be accepted later on).