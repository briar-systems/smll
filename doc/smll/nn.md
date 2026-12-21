[smll](README.md) / **nn**

# smll.nn

model parameters, layers and differentiable losses. keep the model alive until all borrowing tapes finish

Source: [`src/nn.mach`](../../src/nn.mach)

Uses types from [`smll.backend`](backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Model`](#model) | `rec` | persistent registry of parameters and buffers in creation order |
| [`Parameter`](#parameter) | `rec` | one named persistent tensor shared across forward passes |
| [`Linear`](#linear) | `rec` | affine transform applied to the last axis |
| [`Embedding`](#embedding) | `rec` | lookup table mapping integer ids to learned vectors |
| [`BatchNorm`](#batchnorm) | `rec` | per-feature normalization with batch statistics in training and running statistics in inference |

| Functions | |
| :--- | :--- |
| [`init`](#init) | initialize a model on the CPU in double precision with a reproducible random stream |
| [`place`](#place) | move an empty model to a device and precision before registering anything |
| [`dnit`](#dnit) | free every layer and parameter after releasing optimizers and tapes |
| [`parameter`](#parameter-1) | register a zero-filled trainable tensor |
| [`buffer`](#buffer) | register a zero-filled persistent tensor that optimizers leave alone |
| [`linear`](#linear-1) | register a layer with Glorot uniform weights and zero bias |
| [`forward`](#forward) | compute x times weight plus bias |
| [`embedding`](#embedding-1) | register a lookup table with unit-variance uniform entries |
| [`lookup`](#lookup) | select the vector of each id |
| [`batch_norm`](#batch_norm) | register batch normalization with unit scale, zero shift, zero running mean and unit running variance |
| [`normalize`](#normalize) | normalize each feature, updating running statistics on training tapes |
| [`mse`](#mse) | average the squared residuals |
| [`log_softmax`](#log_softmax) | compute stable log probabilities by subtracting each final-axis maximum |
| [`softmax`](#softmax) | normalize the last axis into probabilities |
| [`cross_entropy`](#cross_entropy) | average negative log likelihood over the batch |
| [`layer_norm`](#layer_norm) | standardize the last axis using population variance |
| [`dropout`](#dropout) | randomly zero elements during training and rescale survivors |
| [`attention`](#attention) | apply scaled dot-product attention with broadcast batch axes |
| [`causal_attention`](#causal_attention) | mask future keys before softmax for equal query and key lengths |

---

## Types

### Model

```mach
pub rec Model {
    memory: Tape;
    rng:    std.rand.Rng;
    first:  *Parameter;
    last:   *Parameter;
    count:  usize;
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

### Parameter

```mach
pub rec Parameter {
    value:     *Tensor;
    name:      *u8;
    trainable: u1;
    next:      *Parameter;
}
```

one named persistent tensor shared across forward passes

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `*Tensor` | dense tensor owned by the model |
| `name` | `*u8` | unique key used by safetensors, owned by the model |
| `trainable` | `u1` | whether optimizers update it and backward fills its gradient |
| `next` | `*Parameter` | next registered tensor or nil |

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
| `weight` | `*Parameter` | matrix shaped [inputs, outputs] |
| `bias` | `*Parameter` | vector of length outputs |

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

### dnit

```mach
pub fun dnit(m: *Model)
```

free every layer and parameter after releasing optimizers and tapes

| Parameter | |
| :--- | :--- |
| `m` | initialized model |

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

### linear

```mach
pub fun linear(m: *Model, name: *u8, inputs: usize, outputs: usize) *Linear
```

register a layer with Glorot uniform weights and zero bias

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `name` | prefix of the weight and bias keys |
| `inputs` | positive input feature count |
| `outputs` | positive output feature count |
| **returns** | layer or nil on failure |

### forward

```mach
pub fun forward(t: *Tape, layer: *Linear, x: *Tensor) *Tensor
```

compute x times weight plus bias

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

normalize each feature, updating running statistics on training tapes

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `layer` | layer owned by a live model |
| `x` | input with the layer's feature axis |
| **returns** | normalized tensor of the input shape or nil on failure |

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

### cross_entropy

```mach
pub fun cross_entropy(t: *Tape, logits: *Tensor, labels: *usize, count: usize) *Tensor
```

average negative log likelihood over the batch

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

