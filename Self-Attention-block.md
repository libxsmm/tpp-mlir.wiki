In self-attention from "Attention is all you need":

- [B] Batch dimension = 64

- [T] Sequence length = 32 (to be confirmed)

- [De] Embedding lenght (or dmodel) = 512

- [heads] = 8

- key_dim = value_dim = De/heads = 64

Starting point, Python code:

```python
import tensorflow as tf
import keras_nlp
from tensorflow.python.pywrap_mlir import import_graphdef
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.python.compiler.mlir import mlir
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

class MultiHeadAttention(tf.Module):
    def __init__(self):
        super().__init__()
        self.model = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=64, use_bias=False)

    @tf.function(jit_compile=True)
    def forward(self, query, key, value):
        return self.model(query, key, value, training=False)


T = 32
de = 512
dv = 64

query = tf.keras.Input(shape=[T, de], batch_size=64, dtype=tf.float32)
value = query
key = query

model = MultiHeadAttention()
concrete_func = model.forward.get_concrete_function(tf.TensorSpec(shape=query.shape, dtype=tf.float32),
                                                    tf.TensorSpec(shape=value.shape, dtype=tf.float32),
                                                    tf.TensorSpec(shape=key.shape, dtype=tf.float32))
concrete_func = convert_variables_to_constants_v2(concrete_func)
graph = concrete_func.graph.as_graph_def()

mlir_tf = import_graphdef(
        graph,
        "tf-standard-pipeline",
        False,
        input_names=["query", "value", "key"],
        input_data_types=["DT_FLOAT", "DT_FLOAT", "DT_FLOAT"],
        input_data_shapes=["64,32,512", "64,32,512", "64,32,512"],
        output_names=["Identity:0"]
    )
print(mlir_tf)
```

Python code in tf dialect:

```mlir
%0 = "tf.Identity"(%cst_3) {_has_manual_control_dependencies = true, device = ""} : (tensor<8x64x512xf32>) -> tensor<8x64x512xf32>
%1 = "tf.Identity"(%cst_1) {_has_manual_control_dependencies = true, device = ""} : (tensor<512x8x64xf32>) -> tensor<512x8x64xf32>
%2 = "tf.Identity"(%cst_0) {_has_manual_control_dependencies = true, device = ""} : (tensor<512x8x64xf32>) -> tensor<512x8x64xf32>
%3 = "tf.Identity"(%cst) {_has_manual_control_dependencies = true, device = ""} : (tensor<512x8x64xf32>) -> tensor<512x8x64xf32>

// projection Wv
V matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x value_dim]
%4 = "tf.Einsum"(%arg2, %3) {device = "", equation = "abc,cde->abde"} : (tensor<64x32x512xf32>, tensor<512x8x64xf32>) -> tensor<64x32x8x64xf32>

// projection Wq
Q matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x key_dim]
%5 = "tf.Einsum"(%arg0, %2) {device = "", equation = "abc,cde->abde"} : (tensor<64x32x512xf32>, tensor<512x8x64xf32>) -> tensor<64x32x8x64xf32>

// Scaling factor on Q: https://github.com/keras-team/keras/blob/v2.12.0/keras/layers/attention/multi_head_attention.py#L523
%6 = "tf.Mul"(%5, %cst_2) {device = ""} : (tensor<64x32x8x64xf32>, tensor<f32>) -> tensor<64x32x8x64xf32>

// projection Wk
K matrix: [B x T x De] [De x heads x key_dim] => [B x T x heads x key_dim]
%7 = "tf.Einsum"(%arg1, %1) {device = "", equation = "abc,cde->abde"} : (tensor<64x32x512xf32>, tensor<512x8x64xf32>) -> tensor<64x32x8x64xf32>

// Dot product between query and key
[B x T x heads x key_dim][B x T x heads x key_dim] => [B x heads x T x T]
%8 = "tf.Einsum"(%7, %6) {device = "", equation = "aecd,abcd->acbe"} : (tensor<64x32x8x64xf32>, tensor<64x32x8x64xf32>) -> tensor<64x8x32x32xf32>
%9 = "tf.Softmax"(%8) {device = ""} : (tensor<64x8x32x32xf32>) -> tensor<64x8x32x32xf32>
%10 = "tf.Identity"(%9) {device = ""} : (tensor<64x8x32x32xf32>) -> tensor<64x8x32x32xf32>

// Dot product between softmax result and value
[B x heads x T x T] [B x T x heads x value_dim] => [B x T x heads x value_dim]
%11 = "tf.Einsum"(%10, %4) {device = "", equation = "acbe,aecd->abcd"} : (tensor<64x8x32x32xf32>, tensor<64x32x8x64xf32>) -> tensor<64x32x8x64xf32>

// projection Wo
[B x T x heads x value_dim] [heads x value_dim x De] => [B x T x De]
%12 = "tf.Einsum"(%11, %0) {device = "", equation = "abcd,cde->abe"} : (tensor<64x32x8x64xf32>, tensor<8x64x512xf32>) -> tensor<64x32x512xf32>
%13 = "tf.Identity"(%12) {device = ""} : (tensor<64x32x512xf32>) -> tensor<64x32x512xf32>
return %13 : tensor<64x32x512xf32>
```

full code with weights: https://gist.github.com/chelini/6e5aabc3b4dd5bac4a0c66bb96b4be2e

Previous code converted to StableHlo using `tf-opt -tf-lower-to-mlprogram-and-hlo`

```mlir
%7 = stablehlo.einsum %arg2, %3, config = "abc,cde->abde" : (tensor<64x32x512xf32>, tensor<512x8x64xf32>) -> tensor<64x32x8x64xf32>
%8 = stablehlo.einsum %arg0, %4, config = "abc,cde->abde" : (tensor<64x32x512xf32>, tensor<512x8x64xf32>) -> tensor<64x32x8x64xf32>
%9 = stablehlo.multiply %8, %0 : tensor<64x32x8x64xf32>
%10 = stablehlo.einsum %arg1, %5, config = "abc,cde->abde" : (tensor<64x32x512xf32>, tensor<512x8x64xf32>) -> tensor<64x32x8x64xf32>
%11 = stablehlo.einsum %10, %9, config = "aecd,abcd->acbe" : (tensor<64x32x8x64xf32>, tensor<64x32x8x64xf32>) -> tensor<64x8x32x32xf32>
%12 = stablehlo.reduce(%11 init: %2) across dimensions = [3] : (tensor<64x8x32x32xf32>, tensor<f32>) -> tensor<64x8x32xf32>
    reducer(%arg3: tensor<f32>, %arg4: tensor<f32>)  {
    %23 = stablehlo.maximum %arg3, %arg4 : tensor<f32>
    stablehlo.return %23 : tensor<f32>
}
%13 = stablehlo.reshape %12 : (tensor<64x8x32xf32>) -> tensor<64x8x32x1xf32>
%14 = stablehlo.broadcast_in_dim %13, dims = [0, 1, 2, 3] : (tensor<64x8x32x1xf32>) -> tensor<64x8x32x32xf32>
%15 = stablehlo.subtract %11, %14 : tensor<64x8x32x32xf32>
%16 = stablehlo.exponential %15 : tensor<64x8x32x32xf32>
%17 = stablehlo.reduce(%16 init: %1) across dimensions = [3] : (tensor<64x8x32x32xf32>, tensor<f32>) -> tensor<64x8x32xf32>
     reducer(%arg3: tensor<f32>, %arg4: tensor<f32>)  {
      %23 = stablehlo.add %arg3, %arg4 : tensor<f32>
      stablehlo.return %23 : tensor<f32>
}
%18 = stablehlo.reshape %17 : (tensor<64x8x32xf32>) -> tensor<64x8x32x1xf32>
%19 = stablehlo.broadcast_in_dim %18, dims = [0, 1, 2, 3] : (tensor<64x8x32x1xf32>) -> tensor<64x8x32x32xf32>
%20 = stablehlo.divide %16, %19 : tensor<64x8x32x32xf32>
%21 = stablehlo.einsum %20, %7, config = "acbe,aecd->abcd" : (tensor<64x8x32x32xf32>, tensor<64x32x8x64xf32>) -> tensor<64x32x8x64xf32>
%22 = stablehlo.einsum %21, %6, config = "abcd,cde->abe" : (tensor<64x32x8x64xf32>, tensor<8x64x512xf32>) -> tensor<64x32x512xf32>
return %22 : tensor<64x32x512xf32>
```

see full IR here: https://gist.github.com/chelini/358f4fabf2c7683184cce9a329513ca2