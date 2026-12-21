[smll](README.md) / **nn**

# smll.nn

model parameters, dense layers and differentiable losses. keep the model alive until all borrowing tapes finish

Source: [`src/nn.mach`](../../src/nn.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Model`](#model) | `rec` | persistent parameter registry in creation order |
| [`Parameter`](#parameter) | `rec` | one trainable value shared across forward passes |
| [`Linear`](#linear) | `rec` | affine transform applied to the last axis |

| Functions | |
| :--- | :--- |
| [`init`](#init) | initialize a model with a reproducible random stream |
| [`dnit`](#dnit) | free every layer and parameter after releasing optimizers and tapes |
| [`parameter`](#parameter-1) | register a zero-filled trainable tensor |
| [`linear`](#linear-1) | register a layer with Glorot uniform weights and zero bias |
| [`forward`](#forward) | compute x times weight plus bias |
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

persistent parameter registry in creation order. keep its address stable

| Field | Type | |
| :--- | :--- | :--- |
| `memory` | `Tape` | owns all layers, weights and persistent gradients |
| `rng` | `std.rand.Rng` | initialization and sampling stream |
| `first` | `*Parameter` | first registered parameter |
| `last` | `*Parameter` | last registered parameter |
| `count` | `usize` | number of distinct registered parameters |

### Parameter

```mach
pub rec Parameter {
    value: *Tensor;
    next:  *Parameter;
}
```

one trainable value shared across forward passes

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `*Tensor` | dense tracked tensor owned by the model |
| `next` | `*Parameter` | next registered parameter or nil |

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

## Functions

### init

```mach
pub fun init(m: *Model, seed: u64) u1
```

initialize a model with a reproducible random stream

| Parameter | |
| :--- | :--- |
| `m` | uninitialized destination |
| `seed` | seed for parameter initialization |
| **returns** | one on success, zero on allocation failure |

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
pub fun parameter(m: *Model, dims: *usize, rank: usize) *Parameter
```

register a zero-filled trainable tensor

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| **returns** | parameter or nil with the error in model memory |

### linear

```mach
pub fun linear(m: *Model, inputs: usize, outputs: usize) *Linear
```

register a layer with Glorot uniform weights and zero bias

| Parameter | |
| :--- | :--- |
| `m` | initialized model |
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

