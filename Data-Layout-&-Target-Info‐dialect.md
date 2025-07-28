# Data Layout and Target Information - raison d'être

Data Layout and Target Information is crucial in ensuring the correctness of lowerings
(e.g. bitwidth of datatypes like pointers)
and attaining optimal performance
(e.g. tiling with vector unit widths & cache sizes in mind).
Despite being crucial, these target-dependent parameters are often passed into a pipeline as last-minute, tagged-on "magic values".
MLIR's DLTI-dialect provides an alternative:
annotate IR with hardware-describing attributes and query them through a simple API.
This enables transforms to automatically obtain appropriate parameters from target info.
Additionally cost models can query (and be queried through) DLTI and DLTI can facilitate auto-tuning - see the below.

## Dict-like (nested) attributes to encode arbitrary hardware info in a structured way

## Transforms can query DLTI to automatically fill in relevant parameters

- _TODO_: explain C++ interfaces (old and query-interface)
- _TODO_: explain `transform.dlti.query` and its role in schedules

### Transform-dialect schedules and DTLI
   * e.g. can specify parameter spaces to facilitate autotuning.

## Exposing info fetched from elsewhere through the query interface

### LLVM's Data Layout and Target Transform Info can be made accessible to MLIR infrastructure

### cost models can respond to DLTI-queries while themselves relying on DLTI-queries;



# General TODOs for this document

- Describe pre-summer 2024 state of DLTI.
- Describe new functionality added since then, i.e. query interface and helpers, support for nested attributes and querying, WIP on shadowing.

# Cost model-based parameter selection mediated through DLTI

## Intro

Magic values that crop up in our pipelines and schedules as parameters tend to come either from target info or from knob tuning (often done manually).
This section addresses automatic parameter selection when this parameter selection is a _function_ from target info.
Some times a parameter we need is a value that describes the hardware in a direct fashion, e.g. the size of the `index` type (similar to pointer size).
Here the parameter selection can be thought of as the _identity_ function, or rather a projection function.

We now consider the case when the parameter selection function is based on a `cost model` - a heuristic which is able to "score" alternatives - on the target info.
In particular, we consider the case where the parameter selection function makes use of the same DLTI interface as the target info itself.
This makes it possible to have:
1. cost model-based parameter selection perform _recursive_ queries for target info that it depends on
2. easy changes between parameters obtained directed from hardware info (e.g. provided as elements of a dict) and cost model-mediated selection for the same parameters, e.g. to facilitate rapid prototyping & debuggin.

## Motivating examples

The following is working locally:
```mlir
module attributes { test.dlti =
  #dlti.target_system_spec<"CPU" =
    #dlti.target_device_spec<"vector unit" =
      #dlti.map<"registers fit" = #dlti.map<f32 = 32 : i32>>>> } {
  func.func @matmul_tensors(
    %arg0: tensor<?x?xf32>, %arg1: tensor<?x?xf32>, %arg2: tensor<?x?xf32>)
      -> tensor<?x?xf32> attributes {test.dlti = #dlti.matmul_cost_model } {
    // expected-remark @below {{fits this many f32s: 32 : i32}}
    // expected-remark @below {{M blocking factor: 5 : i64}}
    // expected-remark @below {{N blocking factor: 6 : i64}}
    %0 = linalg.matmul  ins(%arg0, %arg1: tensor<?x?xf32>, tensor<?x?xf32>)
                       outs(%arg2: tensor<?x?xf32>)
      -> tensor<?x?xf32>
    return %0 : tensor<?x?xf32>
  }
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op) {
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %param = transform.dlti.query ["CPU", "vector unit", "registers fit", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %param, "fits this many f32s:" at %matmul : !transform.any_param, !transform.any_op
    %blockM = transform.dlti.query ["register block", "matmul", "M", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    %blockN = transform.dlti.query ["register block", "matmul", "N", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %blockM, "M blocking factor:" at %matmul : !transform.any_param, !transform.any_op
    transform.debug.emit_param_as_remark %blockN, "N blocking factor:" at %matmul : !transform.any_param, !transform.any_op
    //%tiled, %loops:2 = transform.structured.tile_using_for %matmul tile_sizes [%blockM,%blockN] : (!transform.any_op, !transform.any_param, !transform.any_param) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

That is, by attaching `#dlti.matmul_cost_model` on an ancestor DLTI queries on an op give responses to queries like `["register block", "matmul", "M", f32]` given that the `#dlti.matmul_cost_model` is able to get its HW info query `["CPU", "vector unit", "registers fit", f32]` answered … by something, in this case just a nested map. (The names and structuring of the keys is … not great - will do better next time.)

--- 

The following example is the same except that the HW description claims it can fit more f32s in registers (and that the cost model is a sibling of the HW info). As such, the C++ that implements the query() method of #dlti.matmul_cost_model now responds with bigger sizes:

```mlir
module attributes { test.dlti =
  #dlti.target_system_spec<"CPU" =
    #dlti.target_device_spec<"vector unit" =
      #dlti.map<"registers fit" = #dlti.map<f32 = 64 : i32>>>>, test.cost_model = #dlti.matmul_cost_model } {
  func.func @matmul_tensors(
    %arg0: tensor<?x?xf32>, %arg1: tensor<?x?xf32>, %arg2: tensor<?x?xf32>)
      -> tensor<?x?xf32> attributes { } {
    // expected-remark @below {{fits this many f32s: 64 : i32}}
    // expected-remark @below {{M blocking factor: 6 : i64}}
    // expected-remark @below {{N blocking factor: 10 : i64}}
    %0 = linalg.matmul  ins(%arg0, %arg1: tensor<?x?xf32>, tensor<?x?xf32>)
                       outs(%arg2: tensor<?x?xf32>)
      -> tensor<?x?xf32>
    return %0 : tensor<?x?xf32>
  }
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op) {
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %param = transform.dlti.query ["CPU", "vector unit", "registers fit", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %param, "fits this many f32s:" at %matmul : !transform.any_param, !transform.any_op
    %blockM = transform.dlti.query ["register block", "matmul", "M", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    %blockN = transform.dlti.query ["register block", "matmul", "N", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %blockM, "M blocking factor:" at %matmul : !transform.any_param, !transform.any_op
    transform.debug.emit_param_as_remark %blockN, "N blocking factor:" at %matmul : !transform.any_param, !transform.any_op
    //%tiled, %loops:2 = transform.structured.tile_using_for %matmul tile_sizes [%blockM,%blockN] : (!transform.any_op, !transform.any_param, !transform.any_param) -> (!transform.any_op, !transform.any_op, !transform.any_op)
    transform.yield
  }
}
```

---

And here’s a variation on the theme: as it can be rather opaque which keys a queryable attribute will accept/can respond to, here’s an attempt to have a cost model attribute that only takes the pertinent “runtime” keys, i.e. the things a transform can only figure out when it sees IR. In this case, #dlti.matmul_register_blocking_model only responds to queries with a type as the sole key. The response is an ArrayAttr of IntegerAttrs representing the dims M and N.

```mlir
module attributes {
  test.dlti = #dlti.target_system_spec<"CPU" =
    #dlti.target_device_spec<"vector unit" =
      #dlti.map<"registers fit" = #dlti.map<f32 = 64 : i32>>>>,
  test.cost_model = #dlti.map<"register block" =
    #dlti.map<"matmul" =
      #dlti.matmul_register_blocking_model >> } {
  func.func @matmul_tensors(
    %arg0: tensor<?x?xf32>, %arg1: tensor<?x?xf32>, %arg2: tensor<?x?xf32>)
      -> tensor<?x?xf32> attributes { } {
    // expected-remark @below {{fits this many f32s: 64 : i32}}
    // expected-remark @below {{blocking factors: [6, 10]}}
    %0 = linalg.matmul  ins(%arg0, %arg1: tensor<?x?xf32>, tensor<?x?xf32>)
                       outs(%arg2: tensor<?x?xf32>)
      -> tensor<?x?xf32>
    return %0 : tensor<?x?xf32>
  }
}

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg: !transform.any_op) {
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %arg : (!transform.any_op) -> !transform.any_op
    %param = transform.dlti.query ["CPU", "vector unit", "registers fit", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %param, "fits this many f32s:" at %matmul : !transform.any_param, !transform.any_op
    %blockFactors = transform.dlti.query ["register block", "matmul", f32] at %matmul : (!transform.any_op) -> !transform.any_param
    transform.debug.emit_param_as_remark %blockFactors, "blocking factors:" at %matmul : !transform.any_param, !transform.any_op
    transform.yield
  }
}
```

This approach makes the hidden query interface of the attributes as minimal as possible, though at the expensive of more noisy IR.

```cpp
FailureOr<Attribute>
MatmulRegisterBlockingModelAttr::query(AttrQueryContext *context) {
  QueryableKey elemTypeKey = context->peekKey(/*index=*/0);
  Type elemType;
  if (!(elemType = dyn_cast<Type>(elemTypeKey)))
    return ::mlir::failure();

  MLIRContext *ctx = getContext();
  FailureOr<Attribute> maybeSpaceInRegisters = context->query(
      {StringAttr::get(ctx, "CPU"), StringAttr::get(ctx, "vector unit"),
       StringAttr::get(ctx, "registers fit"), elemType});

  LLVM_DEBUG(
      llvm::dbgs() << "MatmulRegisterBlockingModelAttr::query: before query "
                      "for space in registers\n");

  if (failed(maybeSpaceInRegisters)) {
    LLVM_DEBUG(llvm::dbgs()
               << "MatmulRegisterBlockingModelAttr::query: query failed\n");
    return ::mlir::failure();
  }
  LLVM_DEBUG(
      llvm::dbgs() << "MatmulRegisterBlockingModelAttr::query: after query "
                      "for space in registers\n");

  auto spaceInRegisters =
      dyn_cast<IntegerAttr>(*maybeSpaceInRegisters).getInt();

  Type i64 = IntegerType::get(ctx, 64);
  if (spaceInRegisters >= 32 && spaceInRegisters < 64) {
    context->consumeKey();
    return ArrayAttr::get(ctx,
                          {IntegerAttr::get(i64, 5), IntegerAttr::get(i64, 6)});
  } else if (spaceInRegisters >= 64 && spaceInRegisters < 128) {
    context->consumeKey();
    return ArrayAttr::get(
        ctx, {IntegerAttr::get(i64, 6), IntegerAttr::get(i64, 10)});
  }

  return ::mlir::failure();
}
```

# Obtaining Data Layout & Target Info directly from LLVM backends

```mlir
module attributes { llvm.target = #llvm.target<triple = "x86_64-unknown-linux",
                                               chip = "skylake",
                                               features = "+mmx,+sse"> } {
}
```
when passed through `mlir-opt -llvm-data-layout-from-target` gives
```mlir
module attributes {dlti.dl_spec = #llvm.data_layout<"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128">, llvm.target = #llvm.target<triple = "x86_64-unknown-linux", chip = "skylake", features = "+mmx,+sse">} {
}
```
or (per some people's preference):
```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<"dlti.endianness" = "little", "dlti.mangling_mode" = "e", "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.stack_alignment" = 128 : i64, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i128 = dense<128> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f80 = dense<128> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>>, llvm.target = #llvm.target<triple = "x86_64-unknown-linux", chip = "skylake", features = "+mmx,+sse">} {
}
```

Similar for 
```mlir
module attributes { dlti.dl_spec = #dlti.dl_spec<index = 32>,
                    llvm.target = #llvm.target<triple = "x86_64-unknown-linux",
                                               chip = "skylake",
                                               features = "+mmx,+sse"> } {
}
```
when passed through `mlir-opt -llvm-data-layout-from-target` gives
```mlir
module attributes {dlti.dl_spec = #dlti.dl_spec<"dlti.endianness" = "little", "dlti.mangling_mode" = "e", "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.stack_alignment" = 128 : i64, !llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, !llvm.ptr = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i128 = dense<128> : vector<2xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f80 = dense<128> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, index = 32 : i64>, llvm.target = #llvm.target<triple = "x86_64-unknown-linux", chip = "skylake", features = "+mmx,+sse">} {
}
```

The main is to extend attributes like `#llvm.target` to also respond to queries like `["CPU", "vector unit", "registers fit", f32]` by directly obtaining this information from the correct LLVM backend.