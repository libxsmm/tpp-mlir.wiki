
// Self attention key = value = query
```
%0 = "tf.Identity"(%cst_3) {_has_manual_control_dependencies = true, device = ""} : (tensor<8x64x512xf32>) -> tensor<8x64x512xf32>
%1 = "tf.Identity"(%cst_1) {_has_manual_control_dependencies = true, device = ""} : (tensor<512x8x64xf32>) -> tensor<512x8x64xf32>
%2 = "tf.Identity"(%cst_0) {_has_manual_control_dependencies = true, device = ""} : (tensor<512x8x64xf32>) -> tensor<512x8x64xf32>
%3 = "tf.Identity"(%cst) {_has_manual_control_dependencies = true, device = ""} : (tensor<512x8x64xf32>) -> tensor<512x8x64xf32>

// V matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x value_dim]
%4 = "tf.Einsum"(%arg2, %3) {device = "", equation = "abc,cde->abde"} : (tensor<64x5x512xf32>, tensor<512x8x64xf32>) -> tensor<64x5x8x64xf32>

// Q matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x key_dim]
%5 = "tf.Einsum"(%arg0, %2) {device = "", equation = "abc,cde->abde"} : (tensor<64x5x512xf32>, tensor<512x8x64xf32>) -> tensor<64x5x8x64xf32>

// Scaling factor on Q: https://github.com/keras-team/keras/blob/v2.12.0/keras/layers/attention/multi_head_attention.py#L523
%6 = "tf.Mul"(%5, %cst_2) {device = ""} : (tensor<64x5x8x64xf32>, tensor<f32>) -> tensor<64x5x8x64xf32>

// K matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x key_dim]
%7 = "tf.Einsum"(%arg1, %1) {device = "", equation = "abc,cde->abde"} : (tensor<64x5x512xf32>, tensor<512x8x64xf32>) -> tensor<64x5x8x64xf32>

// Dot product between “query” and “key”
[B x T x heads x key_dim][B x T x heads x key_dim]
[B x heads x T x key_dim][B x heads x key_dim x T] // Assuming we want to have a batch dimension B x heads.
[B x heads x T x T]
%8 = "tf.Einsum"(%7, %6) {device = "", equation = "aecd,abcd->acbe"} : (tensor<64x5x8x64xf32>, tensor<64x5x8x64xf32>) -> tensor<64x8x5x5xf32>

// Softmax
%9 = "tf.Softmax"(%8) {device = ""} : (tensor<64x8x5x5xf32>) -> tensor<64x8x5x5xf32>
[B x heads x T x T]

// Dropout
%10 = "tf.Identity"(%9) {device = ""} : (tensor<64x8x5x5xf32>) -> tensor<64x8x5x5xf32>

[B x heads x T x T] [B x T x heads x value_dim]
[B x heads x T x T] [B x heads x T x value_dim]
%11 = "tf.Einsum"(%10, %4) {device = "", equation = "acbe,aecd->abcd"} : (tensor<64x8x5x5xf32>, tensor<64x5x8x64xf32>) -> tensor<64x5x8x64xf32>

[B x T x heads x value_dim] [heads x value_dim x De] => [B x T x De] // in the paper (heads * value_dim) = De
%12 = "tf.Einsum"(%11, %0) {device = "", equation = "abcd,cde->abe"} : (tensor<64x5x8x64xf32>, tensor<8x64x512xf32>) -> tensor<64x5x512xf32>

%13 = "tf.Identity"(%12) {device = ""} : (tensor<64x5x512xf32>) -> tensor<64x5x512xf32>
return %13 : tensor<64x5x512xf32>
```

// printed after -iree-stablehlo-to-iree-input 


```
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#map1 = affine_map<(d0, d1, d2, d3) -> (d0, d2, d1, d3)>
#map2 = affine_map<(d0, d1, d2, d3) -> (d0, d3, d1, d2)>
#map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d3, d2)>
#map4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>
#map5 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>
module {
  func.func @main(%arg0: tensor<64x5x512xf32>, %arg1: tensor<64x5x512xf32>, %arg2: tensor<64x5x512xf32>) -> tensor<64x5x512xf32> {
    %cst = arith.constant -0.000000e+00 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %cst_2 = arith.constant dense_resource<__elided__> : tensor<512x512xf32>
    %cst_3 = arith.constant dense_resource<__elided__> : tensor<512x512xf32>
    %cst_4 = arith.constant dense_resource<__elided__> : tensor<512x512xf32>
    %cst_5 = arith.constant dense_resource<__elided__> : tensor<512x512xf32>
    %cst_6 = arith.constant dense<1.250000e-01> : tensor<64x5x8x64xf32>
    
    // heads * key_dim = De, key_dim = value_dim
    // V matrix: [B x T x De] [De x heads x value_dim] => [B x T x heads x value_dim]
    // V matrix: [[B x T] x De] [De x [heads x value_dim]] = [[B x T] x [heads x value_dim]]
    // V matrix: [B x T x heads x value_dim]
    %collapsed = tensor.collapse_shape %arg2 [[0, 1], [2]] : tensor<64x5x512xf32> into tensor<320x512xf32>
    %0 = tensor.empty() : tensor<320x512xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<320x512xf32>) -> tensor<320x512xf32>
    %2 = linalg.matmul ins(%collapsed, %cst_2 : tensor<320x512xf32>, tensor<512x512xf32>) outs(%1 : tensor<320x512xf32>) -> tensor<320x512xf32, NC->Ncnc>
	// [IB][JB][ib][jb] += [IB][KB][ib][kb] * [JB][KB][kb][jb] // KB reduction count.
	%expanded = tensor.expand_shape %2 [[0, 1], [2, 3]] : tensor<320x512xf32> into tensor<64x5x8x64xf32>
    
	// Q matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x key_dim] heads * key_dim = De
	// Q matrix: [[B x T] x De] [De x [heads x key_dim]] = [[B x T] x [heads x key_dim]]
	// Q matrix: [B x T x heads x key_dim]
	%collapsed_7 = tensor.collapse_shape %arg0 [[0, 1], [2]] : tensor<64x5x512xf32> into tensor<320x512xf32>
    %3 = tensor.empty() : tensor<320x512xf32>
    %4 = linalg.fill ins(%cst_1 : f32) outs(%3 : tensor<320x512xf32>) -> tensor<320x512xf32>
    %5 = linalg.matmul ins(%collapsed_7, %cst_3 : tensor<320x512xf32>, tensor<512x512xf32>) outs(%4 : tensor<320x512xf32>) -> tensor<320x512xf32>
    %expanded_8 = tensor.expand_shape %5 [[0, 1], [2, 3]] : tensor<320x512xf32> into tensor<64x5x8x64xf32>
    
	// Scaling factor on Q
	%6 = tensor.empty() : tensor<64x5x8x64xf32>
    %7 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_8, %cst_6 : tensor<64x5x8x64xf32>, tensor<64x5x8x64xf32>) outs(%6 : tensor<64x5x8x64xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %46 = arith.mulf %in, %in_21 : f32
      linalg.yield %46 : f32
    } -> tensor<64x5x8x64xf32>

	// K matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x key_dim] heads * key_dim = De
	// K matrix: [[B x T] x De] [De x [heads x key_dim]] = [[B x T]x[heads x key_dim]]
	// K matrix: [B x T x heads x key_dim]
    %collapsed_9 = tensor.collapse_shape %arg1 [[0, 1], [2]] : tensor<64x5x512xf32> into tensor<320x512xf32>
    %8 = tensor.empty() : tensor<320x512xf32>
    %9 = linalg.fill ins(%cst_1 : f32) outs(%8 : tensor<320x512xf32>) -> tensor<320x512xf32>
    %10 = linalg.matmul ins(%collapsed_9, %cst_4 : tensor<320x512xf32>, tensor<512x512xf32>) outs(%9 : tensor<320x512xf32>) -> tensor<320x512xf32>
    %expanded_10 = tensor.expand_shape %10 [[0, 1], [2, 3]] : tensor<320x512xf32> into tensor<64x5x8x64xf32>
	// K matrix: [B x T x heads x key_dim] =>  [B x heads x T x key_dim]
	%11 = tensor.empty() : tensor<64x8x5x64xf32>
    %12 = linalg.generic {indexing_maps = [#map1, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_10 : tensor<64x5x8x64xf32>) outs(%11 : tensor<64x8x5x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x8x5x64xf32>

	// Q matrix: [B x T x heads x key_dim] => [B x heads x key_dim x T]
    %13 = tensor.empty() : tensor<64x8x64x5xf32>
    %14 = linalg.generic {indexing_maps = [#map2, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%7 : tensor<64x5x8x64xf32>) outs(%13 : tensor<64x8x64x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x8x64x5xf32>
	// K matrix: [B x heads x T x key_dim] => [[B x heads] x T x key_dim]
    %collapsed_11 = tensor.collapse_shape %12 [[0, 1], [2], [3]] : tensor<64x8x5x64xf32> into tensor<512x5x64xf32>
	// Q matrix: [B x heads x key_dim x T] => [[B x heads] x key_dim x T]
    %collapsed_12 = tensor.collapse_shape %14 [[0, 1], [2], [3]] : tensor<64x8x64x5xf32> into tensor<512x64x5xf32>
    %15 = tensor.empty() : tensor<512x5x5xf32>
    %16 = linalg.fill ins(%cst_1 : f32) outs(%15 : tensor<512x5x5xf32>) -> tensor<512x5x5xf32>
    %17 = linalg.batch_matmul ins(%collapsed_11, %collapsed_12 : tensor<512x5x64xf32>, tensor<512x64x5xf32>) outs(%16 : tensor<512x5x5xf32>) -> tensor<512x5x5xf32>
    // K * Q: [[B x heads] x T x T]
	%expanded_13 = tensor.expand_shape %17 [[0, 1], [2], [3]] : tensor<512x5x5xf32> into tensor<64x8x5x5xf32>
    %18 = tensor.empty() : tensor<64x8x5x5xf32>
	// K * Q: [[B x heads] x T x T] => [[B x heads] x T x T] (transpose the last two dims T and T)
    %19 = linalg.generic {indexing_maps = [#map3, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_13 : tensor<64x8x5x5xf32>) outs(%18 : tensor<64x8x5x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x8x5x5xf32>

	// SOFTMAX
    %20 = tensor.empty() : tensor<64x8x5xf32>
    %21 = linalg.fill ins(%cst_0 : f32) outs(%20 : tensor<64x8x5xf32>) -> tensor<64x8x5xf32>
	%22 = linalg.generic {indexing_maps = [#map, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%19 : tensor<64x8x5x5xf32>) outs(%21 : tensor<64x8x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      %46 = arith.maxf %out, %in : f32
      linalg.yield %46 : f32
    } -> tensor<64x8x5xf32>
    %expanded_14 = tensor.expand_shape %22 [[0], [1], [2, 3]] : tensor<64x8x5xf32> into tensor<64x8x5x1xf32>
    %23 = tensor.empty() : tensor<64x8x5x5xf32>
    %24 = linalg.generic {indexing_maps = [#map5, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_14 : tensor<64x8x5x1xf32>) outs(%23 : tensor<64x8x5x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x8x5x5xf32>
    %25 = tensor.empty() : tensor<64x8x5x5xf32>
    %26 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%19, %24 : tensor<64x8x5x5xf32>, tensor<64x8x5x5xf32>) outs(%25 : tensor<64x8x5x5xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %46 = arith.subf %in, %in_21 : f32
      linalg.yield %46 : f32
    } -> tensor<64x8x5x5xf32>
    %27 = tensor.empty() : tensor<64x8x5x5xf32>
    %28 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%26 : tensor<64x8x5x5xf32>) outs(%27 : tensor<64x8x5x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      %46 = math.exp %in : f32
      linalg.yield %46 : f32
    } -> tensor<64x8x5x5xf32>
    %29 = tensor.empty() : tensor<64x8x5xf32>
    %30 = linalg.fill ins(%cst : f32) outs(%29 : tensor<64x8x5xf32>) -> tensor<64x8x5xf32>
    %31 = linalg.generic {indexing_maps = [#map, #map4], iterator_types = ["parallel", "parallel", "parallel", "reduction"]} ins(%28 : tensor<64x8x5x5xf32>) outs(%30 : tensor<64x8x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      %46 = arith.addf %out, %in : f32
      linalg.yield %46 : f32
    } -> tensor<64x8x5xf32>
    %expanded_15 = tensor.expand_shape %31 [[0], [1], [2, 3]] : tensor<64x8x5xf32> into tensor<64x8x5x1xf32>
    %32 = tensor.empty() : tensor<64x8x5x5xf32>
    %33 = linalg.generic {indexing_maps = [#map5, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_15 : tensor<64x8x5x1xf32>) outs(%32 : tensor<64x8x5x5xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x8x5x5xf32>
    %34 = tensor.empty() : tensor<64x8x5x5xf32>
    %35 = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%28, %33 : tensor<64x8x5x5xf32>, tensor<64x8x5x5xf32>) outs(%34 : tensor<64x8x5x5xf32>) {
    ^bb0(%in: f32, %in_21: f32, %out: f32):
      %46 = arith.divf %in, %in_21 : f32
      linalg.yield %46 : f32
    } -> tensor<64x8x5x5xf32>

	// V matrix: [B x T x heads x value_dim] => [B x heads x T x value_dim] 
    %36 = tensor.empty() : tensor<64x8x5x64xf32>
    %37 = linalg.generic {indexing_maps = [#map1, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded : tensor<64x5x8x64xf32>) outs(%36 : tensor<64x8x5x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x8x5x64xf32>
    %collapsed_16 = tensor.collapse_shape %35 [[0, 1], [2], [3]] : tensor<64x8x5x5xf32> into tensor<512x5x5xf32>
    %collapsed_17 = tensor.collapse_shape %37 [[0, 1], [2], [3]] : tensor<64x8x5x64xf32> into tensor<512x5x64xf32>
    %38 = tensor.empty() : tensor<512x5x64xf32>
    %39 = linalg.fill ins(%cst_1 : f32) outs(%38 : tensor<512x5x64xf32>) -> tensor<512x5x64xf32>
	SOFTMAX: [[B x heads] x T x T] * [[B x heads] x T x value_dim]
    %40 = linalg.batch_matmul ins(%collapsed_16, %collapsed_17 : tensor<512x5x5xf32>, tensor<512x5x64xf32>) outs(%39 : tensor<512x5x64xf32>) -> tensor<512x5x64xf32>
    %expanded_18 = tensor.expand_shape %40 [[0, 1], [2], [3]] : tensor<512x5x64xf32> into tensor<64x8x5x64xf32>
	[Q * K * V]: [B x heads x T x value_dim]
	%41 = tensor.empty() : tensor<64x5x8x64xf32>
	[Q * K * V]: [B x heads x T x value_dim] => [B x T x heads x value_dim]
    %42 = linalg.generic {indexing_maps = [#map1, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%expanded_18 : tensor<64x8x5x64xf32>) outs(%41 : tensor<64x5x8x64xf32>) {
    ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
    } -> tensor<64x5x8x64xf32>
    %collapsed_19 = tensor.collapse_shape %42 [[0, 1], [2, 3]] : tensor<64x5x8x64xf32> into tensor<320x512xf32>
    %43 = tensor.empty() : tensor<320x512xf32>
    %44 = linalg.fill ins(%cst_1 : f32) outs(%43 : tensor<320x512xf32>) -> tensor<320x512xf32>
	[Q * K * V]: [B x T x heads x value_dim] => [[B x T] x [heads x value_dim]] * Vo[[heads x value_dim] x De]
    %45 = linalg.matmul ins(%collapsed_19, %cst_5 : tensor<320x512xf32>, tensor<512x512xf32>) outs(%44 : tensor<320x512xf32>) -> tensor<320x512xf32>
    %expanded_20 = tensor.expand_shape %45 [[0, 1], [2]] : tensor<320x512xf32> into tensor<64x5x512xf32>
    [B x T x De]
	return %expanded_20 : tensor<64x5x512xf32>
  }
}
```