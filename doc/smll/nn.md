[smll](README.md) / **nn**

# smll.nn

model parameters, layers and differentiable losses. keep the model alive until all borrowing tapes finish

Source: [`src/nn.mach`](../../src/nn.mach)

Uses types from [`smll.backend`](backend.md), [`smll.nn.vision`](nn/vision.md).

| Type | | |
| :--- | :--- | :--- |
| [`Model`](#model) | `rec` | persistent registry of parameters and buffers in creation order |
| [`Parameter`](#parameter) | `rec` | one named persistent tensor shared across forward passes |
| [`Lora`](#lora) | `rec` | low-rank correction to a projection, trained in place of its weight: scale * up * down added to the weight |
| [`Linear`](#linear) | `rec` | affine transform applied to the last axis |
| [`Embedding`](#embedding) | `rec` | lookup table mapping integer ids to learned vectors |
| [`BatchNorm`](#batchnorm) | `rec` | per-feature normalization with batch statistics in training and running statistics in inference |
| [`Conv1d`](#conv1d) | `rec` | cross-correlation of sequences shaped [batch, channels, length] with learned filters, in PyTorch's Conv1d layout |
| [`Conv2d`](#conv2d) | `rec` | cross-correlation of images shaped [batch, channels, height, width] with learned filters, in PyTorch's Conv2d layout |
| [`ConvTranspose2d`](#convtranspose2d) | `rec` | transposed cross-correlation spreading every pixel through learned filters, in PyTorch's ConvTranspose2d layout |
| [`LayerNorm`](#layernorm) | `rec` | learnable layer normalization over the last axis |
| [`GroupNorm`](#groupnorm) | `rec` | normalization of images over groups of channels, each sample by its own statistics, in PyTorch's GroupNorm layout |
| [`RmsNorm`](#rmsnorm) | `rec` | root mean square normalization over the last axis with a learned scale and no shift, as Llama-family models use |
| [`State`](#state) | `rec` | state carried between steps of a recurrent cell |
| [`Cell`](#cell) | `rec` | a recurrent step over one time slice, so any cell runs through unroll |
| [`LSTM`](#lstm) | `rec` | long short-term memory cell with gates in input, forget, cell, output order |
| [`GRU`](#gru) | `rec` | gated recurrent unit with gates in reset, update, candidate order |
| [`MultiHead`](#multihead) | `rec` | multi-head attention with learned query, key, value and output projections |
| [`Positional`](#positional) | `rec` | fixed sinusoidal position codes, computed once on the host and kept in model memory without registration |
| [`Encoder`](#encoder) | `rec` | pre-norm transformer encoder block: attention then a GELU perceptron, each on a normalized residual branch |

| Functions | |
| :--- | :--- |
| [`init`](#init) | initialize a model on the CPU in double precision with a reproducible random stream |
| [`place`](#place) | move an empty model to a device and precision before registering anything |
| [`defer`](#defer) | leave the values of an empty model unset, for one whose weights a load fills |
| [`loaded`](#loaded) | declare every parameter and buffer filled, after which registration sets initial values again |
| [`dnit`](#dnit) | free every layer and parameter after releasing optimizers and tapes |
| [`key`](#key) | format a parameter name or layer prefix with std.format |
| [`parameter`](#parameter-1) | register a zero-filled trainable tensor |
| [`buffer`](#buffer) | register a zero-filled persistent tensor that optimizers leave alone |
| [`freeze`](#freeze) | discard the pending gradient and stop training a parameter |
| [`thaw`](#thaw) | train a frozen parameter again |
| [`freeze_all`](#freeze_all) | freeze every parameter of a model, as for a base model that adapters or a new head are trained on |
| [`thaw_all`](#thaw_all) | thaw every parameter of a model |
| [`uniform`](#uniform) | fill a parameter's value with draws from the model's random stream, uniform within a bound, for layers built from plain parameters |
| [`linear`](#linear-1) | register a layer with Glorot uniform weights and, when it takes one, a zero bias |
| [`forward`](#forward) | compute x times the transposed weight plus bias |
| [`embedding`](#embedding-1) | register a lookup table with unit-variance uniform entries |
| [`lookup`](#lookup) | select the vector of each id |
| [`batch_norm`](#batch_norm) | register batch normalization with unit scale, zero shift, zero running mean and unit running variance |
| [`normalize`](#normalize) | normalize each feature, updating running statistics on training tapes |
| [`conv2d`](#conv2d-1) | register a convolution with weights and bias uniform within one over the square root of the fan-in, PyTorch's default |
| [`conv1d`](#conv1d-1) | register a convolution over sequences with filters and a bias drawn as PyTorch's Conv1d draws them |
| [`grouped_conv1d`](#grouped_conv1d) | register a convolution over sequences whose channels are split into groups, each read by its own filters, initialized as conv1d is with the fan-in of one group |
| [`convolve1d`](#convolve1d) | cross-correlate sequences with the filters of a layer and add its bias |
| [`grouped_conv2d`](#grouped_conv2d) | register a convolution whose channels are split into groups, each read by its own filters, initialized as conv2d is with the fan-in of one group |
| [`convolve`](#convolve) | slide the filters over zero-padded images and add each filter's bias to its channel |
| [`conv_transpose2d`](#conv_transpose2d) | register a transposed convolution with weights and bias uniform within one over the square root of the fan-in PyTorch gives it, the outputs of one group times the filter area |
| [`convolve_transposed`](#convolve_transposed) | spread every pixel through the filters, crop the border and add each output channel's bias |
| [`fold_conv2d`](#fold_conv2d) | fold a batch normalization into the convolution before it, for inference by the running statistics |
| [`fold_conv_transpose2d`](#fold_conv_transpose2d) | fold a batch normalization into the transposed convolution before it, as fold_conv2d does |
| [`fold_conv1d`](#fold_conv1d) | fold a batch normalization into the convolution over sequences before it, as fold_conv2d does |
| [`mse`](#mse) | average the squared residuals |
| [`l1`](#l1) | average the absolute residuals, with zero slope where a residual vanishes |
| [`smooth_l1`](#smooth_l1) | average residuals that are quadratic below beta and linear above it, continuous in value and slope |
| [`huber`](#huber) | average the Huber penalty, smooth L1 scaled by delta so the linear part has slope one |
| [`bce_with_logits`](#bce_with_logits) | average binary cross-entropy between sigmoid probabilities of logits and targets, stable for any logit |
| [`log_softmax`](#log_softmax) | compute stable log probabilities by subtracting each final-axis maximum |
| [`softmax`](#softmax) | normalize the last axis into probabilities |
| [`nll`](#nll) | average negative log likelihood of target classes, picked on the device |
| [`accuracy`](#accuracy) | fraction of positions whose highest score is the target class, computed on the device and never differentiated |
| [`cross_entropy_ignore`](#cross_entropy_ignore) | mean sparse cross-entropy, omitting ignored examples from both the loss and gradient |
| [`cross_entropy`](#cross_entropy) | average negative log likelihood over the batch, uploading the labels once as int32 indices |
| [`layer_norm`](#layer_norm) | standardize the last axis using population variance |
| [`dropout`](#dropout) | randomly zero elements during training and rescale survivors |
| [`attention`](#attention) | apply scaled dot-product attention with broadcast batch axes |
| [`masked_attention`](#masked_attention) | apply scaled dot-product attention after adding a bias to every score, such as one that hides keys by negative infinity |
| [`causal_attention`](#causal_attention) | mask future keys before softmax for equal query and key lengths |
| [`packed_causal_attention`](#packed_causal_attention) | causal self-attention over independent documents packed into equal-length sequences |
| [`causal_attention_offset`](#causal_attention_offset) | causal attention over a suffix of queries against a longer key and value history |
| [`padding_bias`](#padding_bias) | an attention bias that hides the padding of right-padded sequences from every query: zero over the first lengths[b] keys of sequence b and negative infinity over the rest |
| [`layernorm`](#layernorm-1) | register layer normalization with unit scale and zero shift |
| [`standardize`](#standardize) | standardize the last axis, then scale and shift each feature |
| [`groupnorm`](#groupnorm-1) | register group normalization with unit scale and zero shift |
| [`group_normalize`](#group_normalize) | standardize each group of channels of each sample over its channels and positions, then scale and shift each channel |
| [`rmsnorm`](#rmsnorm-1) | register root mean square normalization with unit scale |
| [`rescale`](#rescale) | divide the last axis by the root of its mean square, then scale each feature |
| [`lora`](#lora-1) | register a low-rank adapter for a projection of inputs to outputs, under \<name>.lora_A.weight and \<name>.lora_B.weight as PEFT saves them |
| [`adapt`](#adapt) | add an adapter's correction to the output of the projection it adapts |
| [`lstm`](#lstm-1) | register an LSTM cell, starting the forget gate open so early gradients survive long sequences |
| [`gru`](#gru-1) | register a GRU cell |
| [`lstm_step`](#lstm_step) | advance an LSTM by one time slice |
| [`gru_step`](#gru_step) | advance a GRU by one time slice |
| [`lstm_cell`](#lstm_cell) | an LSTM as a cell for unroll |
| [`gru_cell`](#gru_cell) | a GRU as a cell for unroll |
| [`unroll`](#unroll) | run a cell over the leading time axis, recording every step on the tape |
| [`multihead`](#multihead-1) | register multi-head attention over features of one width |
| [`attend`](#attend) | attend from queries to keys and values, each head over its own slice of the projected width |
| [`headed_attention`](#headed_attention) | attend with each head over its own slice of the width, for models that apply their own projections |
| [`biased_attention`](#biased_attention) | attend with each head over its own slice of the width after adding a bias to every score, which is how padding is hidden and how learned position biases enter |
| [`positional`](#positional-1) | compute sine codes in even columns and cosine codes in odd columns at geometric frequencies |
| [`encode_positions`](#encode_positions) | add position codes along the second-to-last axis |
| [`encoder`](#encoder-1) | register a pre-norm encoder block |
| [`encode`](#encode) | apply an encoder block to a sequence |

---

## Types

### Model

```mach
pub rec Model {
    memory:   Tape;
    rng:      std.rand.Rng;
    first:    *Parameter;
    last:     *Parameter;
    count:    usize;
    deferred: u1;
}
```

persistent registry of parameters and buffers in creation order. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `memory` | `Tape` | owns all layers, weights, buffers and persistent gradients |
| `rng` | `std.rand.Rng` | initialization and sampling stream |
| `first` | `*Parameter` | first registered tensor |
| `last` | `*Parameter` | last registered tensor |
| `count` | `usize` | number of registered tensors, trainable or not |
| `deferred` | `u1` | whether registration leaves values unset for a load to fill |

### Parameter

```mach
pub rec Parameter {
    value:     *Tensor;
    name:      *u8;
    trainable: u1;
    fixed:     u1;
    folded:    u64;
    next:      *Parameter;
}
```

one named persistent tensor shared across forward passes

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `*Tensor` | dense tensor owned by the model |
| `name` | `*u8` | unique key used by safetensors, owned by the model |
| `trainable` | `u1` | whether optimizers update it and backward fills its gradient |
| `fixed` | `u1` | registered as a buffer, which thaw leaves alone |
| `folded` | `u64` | one past the version of the value a fold left, or zero for a tensor no fold changed |
| `next` | `*Parameter` | next registered tensor or nil |

### Lora

```mach
pub rec Lora {
    down:  *Parameter;
    up:    *Parameter;
    scale: f64;
}
```

low-rank correction to a projection, trained in place of its weight: scale * up * down added to the weight

| Field | Type | |
| :--- | :--- | :--- |
| `down` | `*Parameter` | matrix shaped [rank, inputs], which PEFT names lora_A |
| `up` | `*Parameter` | matrix shaped [outputs, rank], which PEFT names lora_B, zero until trained |
| `scale` | `f64` | factor on the correction, alpha / rank |

### Linear

```mach
pub rec Linear {
    weight: *Parameter;
    bias:   *Parameter;
}
```

affine transform applied to the last axis

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | matrix shaped [outputs, inputs], as PyTorch's Linear stores it |
| `bias` | `*Parameter` | vector of length outputs, or nil for a layer without one |

### Embedding

```mach
pub rec Embedding {
    table: *Parameter;
}
```

lookup table mapping integer ids to learned vectors

| Field | Type | |
| :--- | :--- | :--- |
| `table` | `*Parameter` | matrix shaped [vocabulary, width] |

### BatchNorm

```mach
pub rec BatchNorm {
    weight:   *Parameter;
    bias:     *Parameter;
    mean:     *Parameter;
    variance: *Parameter;
    momentum: f64;
    epsilon:  f64;
    axis:     usize;
    frozen:   u1;
    folded:   u1;
}
```

per-feature normalization with batch statistics in training and running statistics in inference

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | per-feature scale, initially one |
| `bias` | `*Parameter` | per-feature shift, initially zero |
| `mean` | `*Parameter` | running mean buffer, not trainable |
| `variance` | `*Parameter` | running unbiased variance buffer, not trainable |
| `momentum` | `f64` | weight of each new batch in the running statistics |
| `epsilon` | `f64` | positive stabilizer added to variance |
| `axis` | `usize` | feature axis of the inputs |
| `frozen` | `u1` | set to normalize by the running statistics on a training tape too and leave them unchanged, as when a pretrained network is fine-tuned on batches too small or too different to re-estimate them |
| `folded` | `u1` | whether the convolution before it has taken over the layer, which then passes its input through |

### Conv1d

```mach
pub rec Conv1d {
    weight:    *Parameter;
    bias:      *Parameter;
    stride:    usize;
    padding:   usize;
    groups:    usize;
    left_pad:  usize;
    right_pad: usize;
    folded:    u1;
}
```

cross-correlation of sequences shaped [batch, channels, length] with learned filters, in PyTorch's Conv1d layout

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | filters shaped [outputs, inputs / groups, width] |
| `bias` | `*Parameter` | vector of length outputs, or nil for a layer without one |
| `stride` | `usize` | positive step between the positions a filter is applied at |
| `padding` | `usize` | zeros added before and after each sequence when both sides match, or zero for asymmetric padding |
| `groups` | `usize` | positive number of channel groups, each read by its own run of filters |
| `left_pad` | `usize` | zeros added before each sequence |
| `right_pad` | `usize` | zeros added after each sequence |
| `folded` | `u1` | whether the layer has taken over a normalization |

### Conv2d

```mach
pub rec Conv2d {
    weight:    *Parameter;
    bias:      *Parameter;
    placement: smll.nn.vision.Placement;
    groups:    usize;
    folded:    u1;
}
```

cross-correlation of images shaped [batch, channels, height, width] with learned filters, in PyTorch's Conv2d layout

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | filters shaped [outputs, inputs / groups, height, width] |
| `bias` | `*Parameter` | vector of length outputs, or nil for a layer without one |
| `placement` | `smll.nn.vision.Placement` | strides, zero border and gaps of the filters |
| `groups` | `usize` | positive number of channel groups, each read by its own run of filters |
| `folded` | `u1` | whether the layer has taken over a normalization |

### ConvTranspose2d

```mach
pub rec ConvTranspose2d {
    weight: *Parameter;
    bias:   *Parameter;
    spread: smll.nn.vision.Transposition;
    groups: usize;
    folded: u1;
}
```

transposed cross-correlation spreading every pixel through learned filters, in PyTorch's ConvTranspose2d layout

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | filters shaped [inputs, outputs / groups, height, width] |
| `bias` | `*Parameter` | vector of length outputs, or nil for a layer without one |
| `spread` | `smll.nn.vision.Transposition` | placement of the reversed convolution and the rows and columns added beyond it |
| `groups` | `usize` | positive number of channel groups, each spread by its own run of filters |
| `folded` | `u1` | whether the layer has taken over a normalization |

### LayerNorm

```mach
pub rec LayerNorm {
    weight:  *Parameter;
    bias:    *Parameter;
    epsilon: f64;
}
```

learnable layer normalization over the last axis

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | per-feature scale, initially one |
| `bias` | `*Parameter` | per-feature shift, initially zero |
| `epsilon` | `f64` | positive stabilizer added to variance |

### GroupNorm

```mach
pub rec GroupNorm {
    weight:  *Parameter;
    bias:    *Parameter;
    groups:  usize;
    epsilon: f64;
}
```

normalization of images over groups of channels, each sample by its own statistics, in PyTorch's GroupNorm layout.
one group is layer normalization over channels and positions, and one group per channel is instance normalization

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | per-channel scale, initially one |
| `bias` | `*Parameter` | per-channel shift, initially zero |
| `groups` | `usize` | positive number of groups, dividing the channels |
| `epsilon` | `f64` | positive stabilizer added to variance |

### RmsNorm

```mach
pub rec RmsNorm {
    weight:  *Parameter;
    epsilon: f64;
}
```

root mean square normalization over the last axis with a learned scale and no shift, as Llama-family models use

| Field | Type | |
| :--- | :--- | :--- |
| `weight` | `*Parameter` | per-feature scale, initially one |
| `epsilon` | `f64` | positive stabilizer added to the mean square |

### State

```mach
pub rec State {
    h: *Tensor;
    c: *Tensor;
}
```

state carried between steps of a recurrent cell

| Field | Type | |
| :--- | :--- | :--- |
| `h` | `*Tensor` | hidden output shaped [..., hidden], nil for zeros before the first step |
| `c` | `*Tensor` | cell memory of the same shape, nil for zeros or for cells without one |

### Cell

```mach
pub rec Cell {
    layer: ptr;
    step:  fun(*Tape, ptr, *Tensor, State) State;
}
```

a recurrent step over one time slice, so any cell runs through unroll

| Field | Type | |
| :--- | :--- | :--- |
| `layer` | `ptr` | cell parameters passed to step |
| `step` | `fun(*Tape, ptr, *Tensor, State) State` | next state from the tape, layer, input shaped [..., features] and previous state, h nil on failure |

### LSTM

```mach
pub rec LSTM {
    input:  *Parameter;
    hidden: *Parameter;
    bias:   *Parameter;
    size:   usize;
}
```

long short-term memory cell with gates in input, forget, cell, output order

| Field | Type | |
| :--- | :--- | :--- |
| `input` | `*Parameter` | input weights shaped [4 hidden, inputs] |
| `hidden` | `*Parameter` | recurrent weights shaped [4 hidden, hidden] |
| `bias` | `*Parameter` | gate bias of length 4 hidden, forget gate initially one |
| `size` | `usize` | hidden width |

### GRU

```mach
pub rec GRU {
    input:       *Parameter;
    hidden:      *Parameter;
    input_bias:  *Parameter;
    hidden_bias: *Parameter;
    size:        usize;
}
```

gated recurrent unit with gates in reset, update, candidate order

| Field | Type | |
| :--- | :--- | :--- |
| `input` | `*Parameter` | input weights shaped [3 hidden, inputs] |
| `hidden` | `*Parameter` | recurrent weights shaped [3 hidden, hidden] |
| `input_bias` | `*Parameter` | bias added to the input projection, length 3 hidden |
| `hidden_bias` | `*Parameter` | bias added to the recurrent projection, length 3 hidden |
| `size` | `usize` | hidden width |

### MultiHead

```mach
pub rec MultiHead {
    query:  *Linear;
    key:    *Linear;
    value:  *Linear;
    output: *Linear;
    heads:  usize;
}
```

multi-head attention with learned query, key, value and output projections

| Field | Type | |
| :--- | :--- | :--- |
| `query` | `*Linear` | projection of queries |
| `key` | `*Linear` | projection of keys |
| `value` | `*Linear` | projection of values |
| `output` | `*Linear` | projection of the merged heads |
| `heads` | `usize` | number of heads, dividing the width |

### Positional

```mach
pub rec Positional {
    table: *Tensor;
}
```

fixed sinusoidal position codes, computed once on the host and kept in model memory without registration

| Field | Type | |
| :--- | :--- | :--- |
| `table` | `*Tensor` | codes shaped [length, width] |

### Encoder

```mach
pub rec Encoder {
    attention_norm: *LayerNorm;
    attention:      *MultiHead;
    mlp_norm:       *LayerNorm;
    expand:         *Linear;
    contract:       *Linear;
}
```

pre-norm transformer encoder block: attention then a GELU perceptron, each on a normalized residual branch

| Field | Type | |
| :--- | :--- | :--- |
| `attention_norm` | `*LayerNorm` | normalization before attention |
| `attention` | `*MultiHead` | self-attention over the sequence |
| `mlp_norm` | `*LayerNorm` | normalization before the perceptron |
| `expand` | `*Linear` | projection from the width to the hidden width |
| `contract` | `*Linear` | projection back to the width |

## Functions

### init

```mach
pub fun init(m: *Model, seed: u64) u1
```

initialize a model on the CPU in double precision with a reproducible random stream

| Parameter | |
| :--- | :--- |
| `m` | uninitialized destination |
| `seed` | seed for parameter initialization |
| **returns** | one on success, zero on allocation failure |

### place

```mach
pub fun place(m: *Model, d: *smll.backend.Device, dtype: smll.backend.DType) u1
```

move an empty model to a device and precision before registering anything

| Parameter | |
| :--- | :--- |
| `m` | initialized model with no registrations |
| `d` | live device that outlives the model |
| `dtype` | representation of parameters, buffers and their gradients |
| **returns** | one on success, zero if the model is not empty or the device refuses |

### defer

```mach
pub fun defer(m: *Model) u1
```

leave the values of an empty model unset, for one whose weights a load fills. registering a parameter then neither
clears nor draws it, and using, reading or saving it fails with T.Error.unloaded until the load succeeds.
safetensors and io loads and checkpoint restores call loaded themselves. the random stream does not advance

| Parameter | |
| :--- | :--- |
| `m` | initialized model with no registrations |
| **returns** | one on success, zero if the model is not empty |

### loaded

```mach
pub fun loaded(m: *Model)
```

declare every parameter and buffer filled, after which registration sets initial values again. a loader calls it
once it has written all of them

| Parameter | |
| :--- | :--- |
| `m` | model, deferred or not |

### dnit

```mach
pub fun dnit(m: *Model)
```

free every layer and parameter after releasing optimizers and tapes

| Parameter | |
| :--- | :--- |
| `m` | initialized model |

### key

```mach
pub fun key(m: *Model, pattern: *u8, args: ...) *u8
```

format a parameter name or layer prefix with std.format

| Parameter | |
| :--- | :--- |
| `m` | model owning the resulting string |
| `pattern` | format string |
| `args` | values filling the format holes |
| **returns** | complete name or nil with the error recorded on the model |

### parameter

```mach
pub fun parameter(m: *Model, name: *u8, dims: *usize, rank: usize) *Parameter
```

register a zero-filled trainable tensor

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | unique key, copied |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| **returns** | parameter or nil with the error in model memory |

### buffer

```mach
pub fun buffer(m: *Model, name: *u8, dims: *usize, rank: usize) *Parameter
```

register a zero-filled persistent tensor that optimizers leave alone

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | unique key, copied |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| **returns** | buffer or nil with the error in model memory |

### freeze

```mach
pub fun freeze(p: *Parameter)
```

discard the pending gradient and stop training a parameter. an existing optimizer keeps its state but skips
the parameter. optimizers created later omit it. changing tracking invalidates outstanding bindings

| Parameter | |
| :--- | :--- |
| `p` | parameter or buffer of a model |

### thaw

```mach
pub fun thaw(p: *Parameter)
```

train a frozen parameter again. an optimizer initialized while it was frozen does not update it

| Parameter | |
| :--- | :--- |
| `p` | parameter of a model. a buffer stays as it is |

### freeze_all

```mach
pub fun freeze_all(m: *Model)
```

freeze every parameter of a model, as for a base model that adapters or a new head are trained on

| Parameter | |
| :--- | :--- |
| `m` | model |

### thaw_all

```mach
pub fun thaw_all(m: *Model)
```

thaw every parameter of a model

| Parameter | |
| :--- | :--- |
| `m` | model |

### uniform

```mach
pub fun uniform(m: *Model, x: *Tensor, bound: f64) u1
```

fill a parameter's value with draws from the model's random stream, uniform within a bound, for layers built
from plain parameters. a deferred model leaves the value and the stream as they are

| Parameter | |
| :--- | :--- |
| `m` | model owning the stream |
| `x` | dense value of one of its parameters |
| `bound` | every draw lies between minus and plus this |
| **returns** | one on success, zero when memory or the upload fails |

### linear

```mach
pub fun linear(m: *Model, name: *u8, inputs: usize, outputs: usize, bias: u1) *Linear
```

register a layer with Glorot uniform weights and, when it takes one, a zero bias

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input feature count |
| `outputs` | positive output feature count |
| `bias` | whether to learn an additive offset for each output |
| **returns** | layer or nil on failure |

### forward

```mach
pub fun forward(t: *Tape, layer: *Linear, x: *Tensor) *Tensor
```

compute x times the transposed weight plus bias

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | input shaped [..., rows, inputs] |
| **returns** | tensor shaped [..., rows, outputs] or nil on failure |

### embedding

```mach
pub fun embedding(m: *Model, name: *u8, vocabulary: usize, width: usize) *Embedding
```

register a lookup table with unit-variance uniform entries

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the table key |
| `vocabulary` | positive number of ids |
| `width` | positive vector length |
| **returns** | layer or nil on failure |

### lookup

```mach
pub fun lookup(t: *Tape, layer: *Embedding, ids: *Tensor) *Tensor
```

select the vector of each id

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `ids` | int32 vector of ids below the vocabulary size, from T.indices |
| **returns** | matrix shaped [ids, width] or nil on failure |

### batch_norm

```mach
pub fun batch_norm(m: *Model, name: *u8, features: usize, axis: usize, momentum: f64, epsilon: f64) *BatchNorm
```

register batch normalization with unit scale, zero shift, zero running mean and unit running variance

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the parameter and buffer keys |
| `features` | positive extent of the feature axis |
| `axis` | feature axis of inputs, one for [batch, channels, ...] images |
| `momentum` | weight in (0, 1] of each batch in the running statistics |
| `epsilon` | positive stabilizer added to variance |
| **returns** | layer or nil on failure |

### normalize

```mach
pub fun normalize(t: *Tape, layer: *BatchNorm, x: *Tensor) *Tensor
```

normalize each feature, updating running statistics on training tapes. a folded layer returns its input, and fails with
a configuration error on a training tape

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | input with the layer's feature axis |
| **returns** | normalized tensor of the input shape or nil on failure |

### conv2d

```mach
pub fun conv2d(m: *Model, name: *u8, inputs: usize, outputs: usize, height: usize, width: usize, placement: smll.nn.vision.Placement, bias: u1) *Conv2d
```

register a convolution with weights and bias uniform within one over the square root of the fan-in, PyTorch's default

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input channel count |
| `outputs` | positive filter count |
| `height` | positive filter rows |
| `width` | positive filter columns |
| `placement` | positive strides, the zero border convolve applies and the gaps between filter taps |
| `bias` | whether the layer adds a trained value to each filter's channel |
| **returns** | layer or nil on failure |

### conv1d

```mach
pub fun conv1d(m: *Model, name: *u8, inputs: usize, outputs: usize, width: usize, stride: usize, padding: usize, bias: u1) *Conv1d
```

register a convolution over sequences with filters and a bias drawn as PyTorch's Conv1d draws them

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input channel count |
| `outputs` | positive filter count |
| `width` | positive filter length |
| `stride` | positive step between the positions a filter is applied at |
| `padding` | zeros added before and after each sequence |
| `bias` | whether the layer adds a trained value to each filter's channel |
| **returns** | layer or nil on failure |

### grouped_conv1d

```mach
pub fun grouped_conv1d(m: *Model, name: *u8, inputs: usize, outputs: usize, groups: usize, width: usize, stride: usize,
    left_pad: usize, right_pad: usize, bias: u1) *Conv1d
```

register a convolution over sequences whose channels are split into groups, each read by its own filters, initialized
as conv1d is with the fan-in of one group. one group per input channel is a depthwise convolution. set left_pad to
width - 1 and right_pad to 0 for causal padding

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input channel count |
| `outputs` | positive filter count |
| `groups` | positive number of groups, dividing inputs and outputs |
| `width` | positive filter length |
| `stride` | positive step between the positions a filter is applied at |
| `left_pad` | zeros added before each sequence |
| `right_pad` | zeros added after each sequence |
| `bias` | whether the layer adds a trained value to each filter's channel |
| **returns** | layer or nil on failure |

### convolve1d

```mach
pub fun convolve1d(t: *Tape, layer: *Conv1d, x: *Tensor) *Tensor
```

cross-correlate sequences with the filters of a layer and add its bias

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | sequences shaped [batch, inputs, length] |
| **returns** | tensor shaped [batch, outputs, (length + left_pad + right_pad - width) / stride + 1] or nil on failure |

### grouped_conv2d

```mach
pub fun grouped_conv2d(m: *Model, name: *u8, inputs: usize, outputs: usize, groups: usize, height: usize, width: usize,
    placement: smll.nn.vision.Placement, bias: u1) *Conv2d
```

register a convolution whose channels are split into groups, each read by its own filters, initialized as conv2d is
with the fan-in of one group. one group per input channel is a depthwise convolution

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input channel count |
| `outputs` | positive filter count |
| `groups` | positive number of groups, dividing inputs and outputs |
| `height` | positive filter rows |
| `width` | positive filter columns |
| `placement` | positive strides, the zero border convolve applies and the gaps between filter taps |
| `bias` | whether the layer adds a trained value to each filter's channel |
| **returns** | layer or nil on failure |

### convolve

```mach
pub fun convolve(t: *Tape, layer: *Conv2d, x: *Tensor) *Tensor
```

slide the filters over zero-padded images and add each filter's bias to its channel

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | images shaped [batch, inputs, height, width] |
| **returns** | images shaped [batch, outputs, rows, columns] or nil on failure |

### conv_transpose2d

```mach
pub fun conv_transpose2d(m: *Model, name: *u8, inputs: usize, outputs: usize, groups: usize, height: usize, width: usize,
    spread: smll.nn.vision.Transposition, bias: u1) *ConvTranspose2d
```

register a transposed convolution with weights and bias uniform within one over the square root of the fan-in
PyTorch gives it, the outputs of one group times the filter area

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input channel count |
| `outputs` | positive output channel count |
| `groups` | positive number of groups, dividing inputs and outputs |
| `height` | positive filter rows |
| `width` | positive filter columns |
| `spread` | placement of the reversed convolution and the rows and columns added beyond it, as vision.reversible accepts |
| `bias` | whether the layer adds a trained value to each output channel |
| **returns** | layer or nil on failure |

### convolve_transposed

```mach
pub fun convolve_transposed(t: *Tape, layer: *ConvTranspose2d, x: *Tensor) *Tensor
```

spread every pixel through the filters, crop the border and add each output channel's bias

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | images shaped [batch, inputs, height, width] |
| **returns** | images shaped [batch, outputs, rows, columns] or nil on failure |

### fold_conv2d

```mach
pub fun fold_conv2d(layer: *Conv2d, norm: *BatchNorm) u1
```

fold a batch normalization into the convolution before it, for inference by the running statistics

call it once the weights are loaded. the pair then computes what it did up to rounding, and running it on a training
tape, or after something else wrote its weights, fails. neither layer may serve anywhere else. a filter, bias or
normalization that is already folded is refused, and another layer that shares one fails when it runs, instead of
computing something else

| Parameter | |
| :--- | :--- |
| `layer` | convolution whose result only norm reads |
| `norm` | normalization over the channels of the result |
| **returns** | one on success, or zero with the pair unchanged and the error on the memory of its model. it is a configuration error where a tensor is folded already, a shape error where the features differ, and a domain error where a folded value is too large for the precision of the weights. after a backend error the pair may be written in part, and then it fails when it runs |

### fold_conv_transpose2d

```mach
pub fun fold_conv_transpose2d(layer: *ConvTranspose2d, norm: *BatchNorm) u1
```

fold a batch normalization into the transposed convolution before it, as fold_conv2d does

| Parameter | |
| :--- | :--- |
| `layer` | transposed convolution whose result only norm reads |
| `norm` | normalization over the channels of the result |
| **returns** | one on success, or zero with the pair unchanged and the error on the memory of its model |

### fold_conv1d

```mach
pub fun fold_conv1d(layer: *Conv1d, norm: *BatchNorm) u1
```

fold a batch normalization into the convolution over sequences before it, as fold_conv2d does

| Parameter | |
| :--- | :--- |
| `layer` | convolution whose result only norm reads |
| `norm` | normalization over the channels of the result |
| **returns** | one on success, or zero with the pair unchanged and the error on the memory of its model |

### mse

```mach
pub fun mse(t: *Tape, prediction: *Tensor, target: *Tensor) *Tensor
```

average the squared residuals

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `prediction` | predicted values |
| `target` | target of exactly the same shape |
| **returns** | scalar loss or nil on failure |

### l1

```mach
pub fun l1(t: *Tape, prediction: *Tensor, target: *Tensor) *Tensor
```

average the absolute residuals, with zero slope where a residual vanishes

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `prediction` | predicted values |
| `target` | target of exactly the same shape |
| **returns** | scalar loss or nil on failure |

### smooth_l1

```mach
pub fun smooth_l1(t: *Tape, prediction: *Tensor, target: *Tensor, beta: f64) *Tensor
```

average residuals that are quadratic below beta and linear above it, continuous in value and slope

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `prediction` | predicted values |
| `target` | target of exactly the same shape |
| `beta` | positive width of the quadratic region |
| **returns** | scalar loss or nil on failure |

### huber

```mach
pub fun huber(t: *Tape, prediction: *Tensor, target: *Tensor, delta: f64) *Tensor
```

average the Huber penalty, smooth L1 scaled by delta so the linear part has slope one

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `prediction` | predicted values |
| `target` | target of exactly the same shape |
| `delta` | positive residual at which the penalty turns linear |
| **returns** | scalar loss or nil on failure |

### bce_with_logits

```mach
pub fun bce_with_logits(t: *Tape, logits: *Tensor, target: *Tensor) *Tensor
```

average binary cross-entropy between sigmoid probabilities of logits and targets, stable for any logit

each term is max(x, 0) - x z + log(1 + exp(-|x|)) with exact slope sigmoid(x) - z everywhere,
including the origin where the composed subgradients would disagree

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `logits` | unnormalized scores |
| `target` | probabilities in [0, 1] of exactly the same shape, differentiable as well |
| **returns** | scalar loss or nil on failure |

### log_softmax

```mach
pub fun log_softmax(t: *Tape, x: *Tensor) *Tensor
```

compute stable log probabilities by subtracting each final-axis maximum

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | log probabilities of matching shape or nil on failure |

### softmax

```mach
pub fun softmax(t: *Tape, x: *Tensor) *Tensor
```

normalize the last axis into probabilities

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | probabilities of matching shape or nil on failure |

### nll

```mach
pub fun nll(t: *Tape, logp: *Tensor, targets: *Tensor) *Tensor
```

average negative log likelihood of target classes, picked on the device

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `logp` | log probabilities shaped [..., classes] |
| `targets` | dense int32 class indices shaped like logp without its last axis, from T.indices |
| **returns** | scalar loss or nil on failure |

### accuracy

```mach
pub fun accuracy(t: *Tape, logits: *Tensor, targets: *Tensor) *Tensor
```

fraction of positions whose highest score is the target class, computed on the device and never differentiated

a target sharing the highest score with other classes counts one over the number of classes sharing it,
the expected result of breaking the tie at random. constant scores therefore report chance, not a perfect result

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `logits` | finite scores shaped [..., classes], raw or normalized |
| `targets` | dense int32 class indices shaped like logits without its last axis, from T.indices |
| **returns** | untracked scalar in [0, 1] or nil on failure |

### cross_entropy_ignore

```mach
pub fun cross_entropy_ignore(t: *Tape, logits: *Tensor, labels: *usize, count: usize, ignore: usize) *Tensor
```

mean sparse cross-entropy, omitting ignored examples from both the loss and gradient

| Parameter | |
| :--- | :--- |
| `t` | training or inference tape |
| `logits` | scores shaped [batch, classes] |
| `labels` | class index per row or the ignored value |
| `count` | number of rows |
| `ignore` | label to skip, including an out-of-range sentinel |
| **returns** | scalar mean or nil with a domain error when every label is ignored |

### cross_entropy

```mach
pub fun cross_entropy(t: *Tape, logits: *Tensor, labels: *usize, count: usize) *Tensor
```

average negative log likelihood over the batch, uploading the labels once as int32 indices

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `logits` | unnormalized scores shaped [batch, classes] |
| `labels` | pointer to count zero-based class indices |
| `count` | batch size |
| **returns** | scalar loss or nil on failure |

### layer_norm

```mach
pub fun layer_norm(t: *Tape, x: *Tensor, epsilon: f64) *Tensor
```

standardize the last axis using population variance

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `epsilon` | positive stabilizer added to variance |
| **returns** | normalized tensor without affine scaling or nil on failure |

### dropout

```mach
pub fun dropout(t: *Tape, x: *Tensor, probability: f64, rng: *std.rand.Rng) *Tensor
```

randomly zero elements during training and rescale survivors

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `probability` | drop probability in [0, 1) |
| `rng` | random stream, optional during inference |
| **returns** | masked tensor, unchanged input in inference, or nil on failure |

### attention

```mach
pub fun attention(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor) *Tensor
```

apply scaled dot-product attention with broadcast batch axes

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `q` | queries shaped [..., query length, depth] |
| `k` | keys shaped [..., key length, depth] |
| `v` | values shaped [..., key length, value depth] |
| **returns** | weighted values or nil on failure |

### masked_attention

```mach
pub fun masked_attention(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor, bias: *Tensor) *Tensor
```

apply scaled dot-product attention after adding a bias to every score, such as one that hides keys by negative
infinity

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `q` | queries shaped [..., query length, depth] |
| `k` | keys shaped [..., key length, depth] |
| `v` | values shaped [..., key length, value depth] |
| `bias` | tensor on this tape that broadcasts against scores shaped [..., query length, key length] |
| **returns** | weighted values or nil on failure |

### causal_attention

```mach
pub fun causal_attention(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor) *Tensor
```

mask future keys before softmax for equal query and key lengths

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `q` | queries shaped [..., query length, depth] |
| `k` | keys shaped [..., key length, depth] |
| `v` | values shaped [..., key length, value depth] |
| **returns** | weighted prefix values or nil on failure |

### packed_causal_attention

```mach
pub fun packed_causal_attention(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor, starts: *usize, count: usize) *Tensor
```

causal self-attention over independent documents packed into equal-length sequences

each row attends from the start of its own document through itself. for lengths 2, 1 and 3, pass
[0, 0, 2, 3, 3, 3]. numbering restarts at zero in each sequence. head axes broadcast as in attention.
the tape copies the boundaries before returning. without packed device support each document runs separately

| Parameter | |
| :--- | :--- |
| `t` | tape for all three inputs |
| `q` | queries shaped [batch, ..., rows, depth] |
| `k` | keys of the same rank shaped [batch, ..., rows, depth] |
| `v` | values of the same rank shaped [batch, ..., rows, value depth] |
| `starts` | batch-major document starts shared by all heads. each repeats the preceding start or equals its row |
| `count` | batch times rows, with at most 2^31 rows per sequence |
| **returns** | attended values or nil on failure, with shape for wrong extents or bounds for invalid starts |

### causal_attention_offset

```mach
pub fun causal_attention_offset(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor, first: usize) *Tensor
```

causal attention over a suffix of queries against a longer key and value history

long histories go through a bounded number of scores at a time, which backward computes again

| Parameter | |
| :--- | :--- |
| `t` | tape for all three inputs |
| `q` | queries shaped [..., rows, depth] |
| `k` | keys shaped [..., keys, depth] |
| `v` | values shaped [..., keys, output depth] |
| `first` | absolute index of the first query in the key history |
| **returns** | attended values or nil on failure |

### padding_bias

```mach
pub fun padding_bias(t: *Tape, lengths: *usize, batch: usize, keys: usize) *Tensor
```

an attention bias that hides the padding of right-padded sequences from every query: zero over the first
lengths[b] keys of sequence b and negative infinity over the rest

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `lengths` | batch valid lengths, each from one to keys |
| `batch` | positive number of sequences |
| `keys` | positive padded length |
| **returns** | untracked bias shaped [batch, 1, 1, keys], which broadcasts over heads and queries, or nil on failure |

### layernorm

```mach
pub fun layernorm(m: *Model, name: *u8, width: usize, epsilon: f64) *LayerNorm
```

register layer normalization with unit scale and zero shift

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `width` | positive extent of the last axis |
| `epsilon` | positive stabilizer added to variance |
| **returns** | layer or nil on failure |

### standardize

```mach
pub fun standardize(t: *Tape, layer: *LayerNorm, x: *Tensor) *Tensor
```

standardize the last axis, then scale and shift each feature

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | input shaped [..., width] |
| **returns** | tensor of the input shape or nil on failure |

### groupnorm

```mach
pub fun groupnorm(m: *Model, name: *u8, groups: usize, channels: usize, epsilon: f64) *GroupNorm
```

register group normalization with unit scale and zero shift

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `groups` | positive number of groups, dividing channels |
| `channels` | positive extent of the channel axis |
| `epsilon` | positive stabilizer added to variance |
| **returns** | layer or nil on failure |

### group_normalize

```mach
pub fun group_normalize(t: *Tape, layer: *GroupNorm, x: *Tensor) *Tensor
```

standardize each group of channels of each sample over its channels and positions, then scale and shift each
channel. training and inference compute the same

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | input shaped [batch, channels, ...], with any number of position axes |
| **returns** | tensor of the input shape or nil on failure |

### rmsnorm

```mach
pub fun rmsnorm(m: *Model, name: *u8, width: usize, epsilon: f64) *RmsNorm
```

register root mean square normalization with unit scale

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight key |
| `width` | positive extent of the last axis |
| `epsilon` | positive stabilizer added to the mean square |
| **returns** | layer or nil on failure |

### rescale

```mach
pub fun rescale(t: *Tape, layer: *RmsNorm, x: *Tensor) *Tensor
```

divide the last axis by the root of its mean square, then scale each feature

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | input shaped [..., width] |
| **returns** | tensor of the input shape or nil on failure |

### lora

```mach
pub fun lora(m: *Model, name: *u8, inputs: usize, outputs: usize, rank: usize, alpha: f64) *Lora
```

register a low-rank adapter for a projection of inputs to outputs, under \<name>.lora_A.weight and
\<name>.lora_B.weight as PEFT saves them. it starts as no change: down is uniform within 1 / sqrt(inputs) and up zero

| Parameter | |
| :--- | :--- |
| `m` | initialized model, which may be another than the one that owns the projection |
| `name` | prefix of the two keys |
| `inputs` | positive input feature count of the projection |
| `outputs` | positive output feature count |
| `rank` | positive rank of the correction |
| `alpha` | positive strength, the correction is scaled by alpha / rank |
| **returns** | adapter or nil on failure |

### adapt

```mach
pub fun adapt(t: *Tape, layer: *Lora, x: *Tensor, y: *Tensor) *Tensor
```

add an adapter's correction to the output of the projection it adapts

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | adapter owned by a live model |
| `x` | the projection's input shaped [..., inputs] |
| `y` | the projection's output shaped [..., outputs] |
| **returns** | y plus scale times x through down and up, or nil on failure |

### lstm

```mach
pub fun lstm(m: *Model, name: *u8, inputs: usize, hidden: usize) *LSTM
```

register an LSTM cell, starting the forget gate open so early gradients survive long sequences

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input feature count |
| `hidden` | positive hidden width |
| **returns** | layer or nil on failure |

### gru

```mach
pub fun gru(m: *Model, name: *u8, inputs: usize, hidden: usize) *GRU
```

register a GRU cell

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input feature count |
| `hidden` | positive hidden width |
| **returns** | layer or nil on failure |

### lstm_step

```mach
pub fun lstm_step(t: *Tape, layer: *LSTM, x: *Tensor, state: State) State
```

advance an LSTM by one time slice

| Parameter | |
| :--- | :--- |
| `t` | tape owning the results and any saved gradients |
| `layer` | cell owned by a live model |
| `x` | input shaped [..., inputs] |
| `state` | previous hidden output and cell memory |
| **returns** | next state, with h nil on failure |

### gru_step

```mach
pub fun gru_step(t: *Tape, layer: *GRU, x: *Tensor, state: State) State
```

advance a GRU by one time slice

| Parameter | |
| :--- | :--- |
| `t` | tape owning the results and any saved gradients |
| `layer` | cell owned by a live model |
| `x` | input shaped [..., inputs] |
| `state` | previous hidden output, c unused |
| **returns** | next state, with h nil on failure |

### lstm_cell

```mach
pub fun lstm_cell(layer: *LSTM) Cell
```

an LSTM as a cell for unroll

| Parameter | |
| :--- | :--- |
| `layer` | cell owned by a live model |
| **returns** | cell stepping the layer |

### gru_cell

```mach
pub fun gru_cell(layer: *GRU) Cell
```

a GRU as a cell for unroll

| Parameter | |
| :--- | :--- |
| `layer` | cell owned by a live model |
| **returns** | cell stepping the layer |

### unroll

```mach
pub fun unroll(t: *Tape, cell: Cell, x: *Tensor, start: State, last: *State) *Tensor
```

run a cell over the leading time axis, recording every step on the tape

| Parameter | |
| :--- | :--- |
| `t` | tape owning the results and any saved gradients |
| `cell` | recurrent step and its parameters |
| `x` | sequence shaped [time, ..., features] |
| `start` | state before the first step, zero fields for zeros |
| `last` | optional destination for the state after the final step |
| **returns** | hidden outputs stacked as [time, ..., hidden] or nil on failure |

### multihead

```mach
pub fun multihead(m: *Model, name: *u8, width: usize, heads: usize) *MultiHead
```

register multi-head attention over features of one width

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the projection keys |
| `width` | positive model width |
| `heads` | positive number of heads dividing width |
| **returns** | layer or nil on failure |

### attend

```mach
pub fun attend(t: *Tape, layer: *MultiHead, query: *Tensor, key: *Tensor, value: *Tensor, causal: u1) *Tensor
```

attend from queries to keys and values, each head over its own slice of the projected width

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `query` | queries shaped [..., query length, width] |
| `key` | keys shaped [..., key length, width] |
| `value` | values shaped [..., key length, width] |
| `causal` | hide later keys from each query, for equal lengths |
| **returns** | tensor shaped like query or nil on failure |

### headed_attention

```mach
pub fun headed_attention(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor, heads: usize, causal: u1) *Tensor
```

attend with each head over its own slice of the width, for models that apply their own projections

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `q` | projected queries shaped [..., query length, width] |
| `k` | projected keys shaped [..., key length, width] |
| `v` | projected values shaped [..., key length, width] |
| `heads` | positive number of heads dividing width |
| `causal` | hide later keys from each query, for equal lengths |
| **returns** | tensor shaped like q or nil on failure |

### biased_attention

```mach
pub fun biased_attention(t: *Tape, q: *Tensor, k: *Tensor, v: *Tensor, heads: usize, bias: *Tensor) *Tensor
```

attend with each head over its own slice of the width after adding a bias to every score, which is how padding
is hidden and how learned position biases enter

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `q` | projected queries shaped [..., query length, width] |
| `k` | projected keys shaped [..., key length, width] |
| `v` | projected values shaped [..., key length, width] |
| `heads` | positive number of heads dividing width |
| `bias` | tensor on this tape that broadcasts against scores shaped [..., heads, query length, key length], such as one from padding_bias |
| **returns** | tensor shaped like q or nil on failure |

### positional

```mach
pub fun positional(m: *Model, length: usize, width: usize) *Positional
```

compute sine codes in even columns and cosine codes in odd columns at geometric frequencies

| Parameter | |
| :--- | :--- |
| `m` | initialized model whose memory keeps the table |
| `length` | positive number of positions |
| `width` | positive code width |
| **returns** | codes or nil on failure, never saved with the weights |

### encode_positions

```mach
pub fun encode_positions(t: *Tape, codes: *Positional, x: *Tensor) *Tensor
```

add position codes along the second-to-last axis

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `codes` | table owned by a live model |
| `x` | input shaped [..., length, width] with length within the table |
| **returns** | tensor of the input shape or nil on failure |

### encoder

```mach
pub fun encoder(m: *Model, name: *u8, width: usize, heads: usize, hidden: usize, epsilon: f64) *Encoder
```

register a pre-norm encoder block

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of every key in the block |
| `width` | positive model width |
| `heads` | positive number of heads dividing width |
| `hidden` | positive perceptron width |
| `epsilon` | positive stabilizer of both normalizations |
| **returns** | block or nil on failure |

### encode

```mach
pub fun encode(t: *Tape, block: *Encoder, x: *Tensor, causal: u1) *Tensor
```

apply an encoder block to a sequence

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `block` | block owned by a live model |
| `x` | sequence shaped [..., length, width] |
| `causal` | hide later positions from each position |
| **returns** | tensor of the input shape or nil on failure |

