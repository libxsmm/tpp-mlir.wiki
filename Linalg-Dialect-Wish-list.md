Main topics we need to fix in the linalg dialect.

# Main Issues

## Explicit broadcast

We want explicit broadcast semantics to linalg ops and not rely on some vague implicit semantics, which can change depending on the input language. Because linalg is an optimization dialect, it should have no strong opinion on semantics, but should be able to represent them all in a compact way.

Broadcasts should also be optional. If omitted, no broadcast is possible and the input and output shapes should all be identical.

There are two main ways to represent (optional) explicit broadcasts:
* Direct attributes (`{ broadcast_a = [1], broadcast_b = [0] }`): Force broadcast on a specific dim. Easy to read and parse. 1:1 with affine maps.
* Affine maps (`{ map_a = { (a0, a1) -> (a1) }, map_b { (b0, b1) -> (b0) } }`): Explicit maps per operand. No ambiguity.

The first way is just syntactic sugar for the second, there is no change in semantics.

## Explicit transpose

We want explicit transpose semantics to linalg ops and not need to create [each new op](https://mlir.llvm.org/docs/Dialects/Linalg/#linalgmatmul_transpose_a-linalgmatmultransposeaop) per transpose type.

Transpose should also be optional. If omitted, no transpose is possible and the input and output shapes should all be identical.

There are three main ways to represent (optional) explicit transposes:
* Direct attributes (`{ transpose_a, transpose_b }`): 1:1 mapping with current transposed ops. Only really works on 2D cases.
* Permute attributes (`{ permute_a = [1, 0], permute_b = [2, 0, 1] }`): Allows _any_ dim permutation. 1:1 with affine maps.
* Affine maps (`{ map_a = { (a0, a1) -> (a1, a0) }, map_b { (b0, b1, b2) -> (b2, b0, b1) } }`): Explicit maps per operand. No ambiguity.

The first way is broken. We should move that to a more general approach.

The second way is just syntactic sugar for affine maps, there is no change in semantics.

## Case for affine maps

The two solutions above have one thing in common: affine maps.

If we allow ops to have their affine maps changed by an _optional_ attribute, we just need to change the parser/printer. Verification will still check that the affine maps is consistent, generalization will still use that affine map to lower to generics, etc.

## Explicit compute type

Current linalg semantics of some ops is to cast the input types to the output type _before_ performing the computation. This works when the output type is larger than the input, but not the other way around.

Encoding cast semantics would be too complex, but adding a `compute_type` simplifies it completely. 

The semantics becomes:
* All input types cast to the compute type
* Operation is performed on the compute type
* Result is cast to the output type and returned

If the input types are the same as the compute type, then the cast is a no-op. Same for outputs. Dead code elimination gets rid of that, but it's also simple to check that on the generalization / lowering process.

# Important Issues

## Common up matmul transpose

## Contract operation

# Later issues

## Convert matmul variants to contraction

## Deal with convolutions