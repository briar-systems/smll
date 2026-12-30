[smll](README.md) / **kernel**

# smll.kernel

maps tensor layouts onto backend commands. one iteration space per call, coalesced and split into rank-four commands

Source: [`src/kernel.mach`](../../src/kernel.mach)

Uses types from [`smll.backend`](backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Binding`](#binding) | `rec` | one tensor view and access mode passed to a custom kernel |

| Functions | |
| :--- | :--- |
| [`fill`](#fill) | write alpha into every element of a view |
| [`pointwise`](#pointwise) | y = alpha * op(a, b) + beta * y with right-aligned broadcasting of a and b to y |
| [`unary`](#unary) | y = alpha * f(a) + beta * y with right-aligned broadcasting of a to y, host backends only |
| [`binary`](#binary) | y = alpha * f(a, b) + beta * y with right-aligned broadcasting of a and b to y, host backends only |
| [`affine`](#affine) | y = alpha * (x * scale + shift) + beta * y with right-aligned broadcasting of scale and shift to y |
| [`rotate`](#rotate) | y = alpha * rot(x, turns, inverse) + beta * y over pairs split along the last axis |
| [`softmax`](#softmax) | y = alpha * softmax(x) + beta * y along the last axis, over a matrix for each index of the axes before the last two |
| [`softmax_grad`](#softmax_grad) | y = alpha * p * (g - sum of p * g along the last axis) + beta * y, the gradient of the scores of a softmax |
| [`dropout`](#dropout) | y = alpha * dropout(x, key, threshold) + beta * y over logical row-major coordinates |
| [`sdpa_saved`](#sdpa_saved) | fused scaled dot-product attention y = alpha * sdpa(q, k, v, bias) + beta * y, optionally writing natural log-sum-exp per query row into lse without alpha or beta |
| [`packed_sdpa_saved`](#packed_sdpa_saved) | submit packed causal self-attention with equal query and key lengths |
| [`sdpa`](#sdpa) | fused scaled dot-product attention y = alpha * sdpa(q, k, v, bias) + beta * y |
| [`sdpa_grad`](#sdpa_grad) | fused backward of scaled dot-product attention into optional destinations dq, dk, and dv |
| [`packed_sdpa_grad`](#packed_sdpa_grad) | submit the gradient of packed causal self-attention with equal query and key lengths |
| [`sdpa_supported`](#sdpa_supported) | whether y's device supports fused forward sdpa for the exact command described by these tensor layouts |
| [`packed_sdpa_supported`](#packed_sdpa_supported) | whether the device supports packed causal self-attention with equal query and key lengths |
| [`sdpa_grad_supported`](#sdpa_grad_supported) | whether the device supports fused sdpa_grad for the exact command described by these tensor layouts |
| [`packed_sdpa_grad_supported`](#packed_sdpa_grad_supported) | whether the device supports the gradient of packed causal self-attention with equal query and key lengths |
| [`adaptive`](#adaptive) | blend an adaptive optimizer direction into a weight or velocity |
| [`reduce`](#reduce) | reduce the axes where x is longer than y |
| [`contract`](#contract) | batched matrix product y = alpha * a b + beta * y over broadcast leading axes, summed over those that y does not have |
| [`convolve`](#convolve) | one of the three convolution commands, y = alpha * op(a, b) + beta * y |
| [`biased_convolve`](#biased_convolve) | a convolution command that adds a term to every channel it writes, y = alpha * (op(a, b) + bias) + beta * y |
| [`pool_max`](#pool_max) | y = alpha * greatest pixel of every window + beta * y |
| [`pool_max_grad`](#pool_max_grad) | y = alpha * gradient of the image under pool_max + beta * y, each window's gradient divided evenly among its ties |
| [`gather`](#gather) | select elements along one axis by an int32 index tensor laid over the output |
| [`scatter`](#scatter) | add slices of a source into distinct destination slices along one axis following a segment plan |
| [`adam`](#adam) | submit a fused Adam/AdamW update or check over dense equal-count tensors |
| [`custom`](#custom) | validate tensor bindings, submit a custom compute kernel, and bump versions on non-zero-grid writes |
| [`argmax`](#argmax) | submit argmax along one axis, writing winning values and int32 indices and bumping output versions on success |
| [`topk`](#topk) | submit top-k selection along one axis, writing descending values and int32 indices and bumping output versions on success |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `MAX_BINDINGS` | `usize` | `32` | most buffer bindings accepted by custom in one dispatch |

## Types

### Binding

```mach
pub rec Binding {
    tensor: *Tensor;
    access: smll.backend.Access;
}
```

one tensor view and access mode passed to a custom kernel

| Field | Type | |
| :--- | :--- | :--- |
| `tensor` | `*Tensor` | live tensor view whose backing buffer is bound in full from byte zero |
| `access` | `smll.backend.Access` | how the kernel accesses the bound buffer |

## Functions

### fill

```mach
pub fun fill(y: *Tensor, value: f64) u1
```

write alpha into every element of a view

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `value` | value to store |
| **returns** | one on submission |

### pointwise

```mach
pub fun pointwise(op: smll.backend.Pointwise, y: *Tensor, a: *Tensor, b: *Tensor, alpha: f64, beta: f64) u1
```

y = alpha * op(a, b) + beta * y with right-aligned broadcasting of a and b to y

| Parameter | |
| :--- | :--- |
| `op` | elementwise operation |
| `y` | destination view |
| `a` | first operand |
| `b` | second operand, nil for unary operations |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### unary

```mach
pub fun unary(y: *Tensor, a: *Tensor, f: fun(f64) f64, alpha: f64, beta: f64) u1
```

y = alpha * f(a) + beta * y with right-aligned broadcasting of a to y, host backends only

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `a` | input operand |
| `f` | scalar map, must be non-nil |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on nil callback, incompatible shapes or unsupported work |

### binary

```mach
pub fun binary(y: *Tensor, a: *Tensor, b: *Tensor, f: fun(f64, f64) f64, alpha: f64, beta: f64) u1
```

y = alpha * f(a, b) + beta * y with right-aligned broadcasting of a and b to y, host backends only

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `a` | first operand |
| `b` | second operand, must be non-nil |
| `f` | scalar zip, must be non-nil |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on nil callback, nil b, incompatible shapes or unsupported work |

### affine

```mach
pub fun affine(y: *Tensor, x: *Tensor, pair: *Tensor, alpha: f64, beta: f64) u1
```

y = alpha * (x * scale + shift) + beta * y with right-aligned broadcasting of scale and shift to y

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `x` | input |
| `pair` | scale at index zero of its first axis and shift at index one, over axes that broadcast to those of y |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### rotate

```mach
pub fun rotate(y: *Tensor, x: *Tensor, turns: *Tensor, inverse: u1, alpha: f64, beta: f64) u1
```

y = alpha * rot(x, turns, inverse) + beta * y over pairs split along the last axis

| Parameter | |
| :--- | :--- |
| `y` | destination view whose last axis is positive and even, disjoint from turns and either disjoint from x or matching its layout |
| `x` | input view with the same shape as y |
| `turns` | angle table holding cosines then sines along its last axis, matching the last axis of y and broadcasting across its others |
| `inverse` | zero for forward rotation (u cos - v sin, v cos + u sin), one for inverse |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, invalid overlap or unsupported work |

### softmax

```mach
pub fun softmax(y: *Tensor, x: *Tensor, bias: *Tensor, rule: *smll.backend.Softmax, alpha: f64, beta: f64) u1
```

y = alpha * softmax(x) + beta * y along the last axis, over a matrix for each index of the axes before the last two

| Parameter | |
| :--- | :--- |
| `y` | destination view whose last axis lies side by side |
| `x` | scores of the same shape and with the same last axis |
| `bias` | terms broadcast to the scores after their scale, or nil |
| `rule` | scale of the scores and how many of them a row sees |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### softmax_grad

```mach
pub fun softmax_grad(y: *Tensor, p: *Tensor, g: *Tensor, alpha: f64, beta: f64) u1
```

y = alpha * p * (g - sum of p * g along the last axis) + beta * y, the gradient of the scores of a softmax

| Parameter | |
| :--- | :--- |
| `y` | destination view whose last axis lies side by side |
| `p` | probabilities of the same shape and with the same last axis |
| `g` | gradient of the probabilities, likewise |
| `alpha` | result scale, which takes in the scale of the scores |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### dropout

```mach
pub fun dropout(y: *Tensor, x: *Tensor, key: u64, threshold: u32, alpha: f64, beta: f64) u1
```

y = alpha * dropout(x, key, threshold) + beta * y over logical row-major coordinates

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `x` | input view matching or broadcasting to y |
| `key` | 64-bit Philox4x32-10 key for this call |
| `threshold` | exclusive 32-bit drop cutoff floor(p * 2^32) |
| `alpha` | survivor scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### sdpa_saved

```mach
pub fun sdpa_saved(y: *Tensor, lse: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, bias: *Tensor, scale: f64, visible: usize, alpha: f64, beta: f64) u1
```

fused scaled dot-product attention y = alpha * sdpa(q, k, v, bias) + beta * y, optionally writing natural
log-sum-exp per query row into lse without alpha or beta

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped [..., rows, value_depth], apart in storage from all operands and injective |
| `lse` | optional destination view shaped [..., rows, 1], matching leading dims of y and apart from all operands |
| `q` | queries shaped [..., rows, depth], leading axes right-aligned to y |
| `k` | keys shaped [..., keys, depth], leading axes right-aligned to y with GQA/MQA zero strides allowed |
| `v` | values shaped [..., keys, value_depth], leading axes matching k's broadcast structure |
| `bias` | optional additive score bias broadcast over [..., rows, keys], nil for none |
| `scale` | finite score scale factor applied before bias |
| `visible` | elements of the first query row visible along keys, at least one and at most keys |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping storage or unsupported work |

### packed_sdpa_saved

```mach
pub fun packed_sdpa_saved(y: *Tensor, lse: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, starts: *Tensor, scale: f64, alpha: f64, beta: f64) u1
```

submit packed causal self-attention with equal query and key lengths

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped [..., rows, value_depth], apart in storage from all operands and injective |
| `lse` | optional destination view shaped [..., rows, 1], matching leading dims of y and apart from all operands |
| `q` | queries shaped [..., rows, depth], leading axes right-aligned to y |
| `k` | keys shaped [..., keys, depth], leading axes right-aligned to y with GQA/MQA zero strides allowed |
| `v` | values shaped [..., keys, value_depth], leading axes matching k's broadcast structure |
| `starts` | untracked dense int32 [batch, 1..., rows, 1] document starts as in backend.Sdpa |
| `scale` | finite score scale factor |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping storage or unsupported work |

### sdpa

```mach
pub fun sdpa(y: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, bias: *Tensor, scale: f64, visible: usize, alpha: f64, beta: f64) u1
```

fused scaled dot-product attention y = alpha * sdpa(q, k, v, bias) + beta * y

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped [..., rows, value_depth], apart in storage from all operands and injective |
| `q` | queries shaped [..., rows, depth], leading axes right-aligned to y |
| `k` | keys shaped [..., keys, depth], leading axes right-aligned to y with GQA/MQA zero strides allowed |
| `v` | values shaped [..., keys, value_depth], leading axes matching k's broadcast structure |
| `bias` | optional additive score bias broadcast over [..., rows, keys], nil for none |
| `scale` | finite score scale factor applied before bias |
| `visible` | elements of the first query row visible along keys, at least one and at most keys |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping storage or unsupported work |

### sdpa_grad

```mach
pub fun sdpa_grad(dq: *Tensor, dk: *Tensor, dv: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, dy: *Tensor, y: *Tensor, lse: *Tensor, bias: *Tensor, scale: f64, visible: usize, alpha: f64, beta: f64) u1
```

fused backward of scaled dot-product attention into optional destinations dq, dk, and dv

| Parameter | |
| :--- | :--- |
| `dq` | optional query gradient destination shaped like q and y, nil to omit dQ |
| `dk` | optional key gradient destination shaped like k (no batch reduction), nil to omit dK |
| `dv` | optional value gradient destination shaped like v (no batch reduction), nil to omit dV |
| `q` | queries shaped [..., rows, depth] |
| `k` | keys shaped [..., keys, depth] |
| `v` | values shaped [..., keys, value_depth] |
| `dy` | incoming output gradient shaped like y |
| `y` | forward attention output shaped [..., rows, value_depth] |
| `lse` | precomputed forward natural log-sum-exp [..., rows, 1] |
| `bias` | optional additive score bias broadcast over [..., rows, keys], nil for none |
| `scale` | finite score scale factor used in forward attention |
| `visible` | elements of the first query row visible along keys, at least one and at most keys |
| `alpha` | result scale applied once to each written output |
| `beta` | previous output scale applied once to each written output, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping/broadcast outputs or unsupported work |

### packed_sdpa_grad

```mach
pub fun packed_sdpa_grad(dq: *Tensor, dk: *Tensor, dv: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, dy: *Tensor, y: *Tensor, lse: *Tensor, starts: *Tensor, scale: f64, alpha: f64, beta: f64) u1
```

submit the gradient of packed causal self-attention with equal query and key lengths

| Parameter | |
| :--- | :--- |
| `dq` | optional query gradient destination shaped like q and y, nil to omit dQ |
| `dk` | optional key gradient destination shaped like k (no batch reduction), nil to omit dK |
| `dv` | optional value gradient destination shaped like v (no batch reduction), nil to omit dV |
| `q` | queries shaped [..., rows, depth] |
| `k` | keys shaped [..., keys, depth] |
| `v` | values shaped [..., keys, value_depth] |
| `dy` | incoming output gradient shaped like y |
| `y` | forward attention output shaped [..., rows, value_depth] |
| `lse` | precomputed forward natural log-sum-exp [..., rows, 1] |
| `starts` | untracked dense int32 [batch, 1..., rows, 1] document starts as in backend.Sdpa |
| `scale` | finite score scale factor used in forward attention |
| `alpha` | result scale applied once to each written output |
| `beta` | previous output scale applied once to each written output, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping/broadcast outputs or unsupported work |

### sdpa_supported

```mach
pub fun sdpa_supported(y: *Tensor, lse: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, bias: *Tensor, scale: f64, visible: usize) u1
```

whether y's device supports fused forward sdpa for the exact command described by these tensor layouts

| Parameter | |
| :--- | :--- |
| `y` | output tensor or stack descriptor |
| `lse` | optional forward lse tensor or stack descriptor, nil when omitted |
| `q` | queries tensor or stack descriptor |
| `k` | keys tensor or stack descriptor |
| `v` | values tensor or stack descriptor |
| `bias` | optional score bias tensor, nil for none |
| `scale` | finite score scale |
| `visible` | elements of the first query row visible along keys |
| **returns** | one when the device claims the built sdpa command, zero otherwise |

### packed_sdpa_supported

```mach
pub fun packed_sdpa_supported(y: *Tensor, lse: *Tensor, q: *Tensor, k: *Tensor, v: *Tensor, starts: *Tensor, scale: f64) u1
```

whether the device supports packed causal self-attention with equal query and key lengths

| Parameter | |
| :--- | :--- |
| `y` | output tensor or stack descriptor |
| `lse` | optional forward lse tensor or stack descriptor, nil when omitted |
| `q` | queries tensor or stack descriptor |
| `k` | keys tensor or stack descriptor |
| `v` | values tensor or stack descriptor |
| `starts` | untracked dense int32 [batch, 1..., rows, 1] document starts as in backend.Sdpa |
| `scale` | finite score scale |
| **returns** | one when the device claims the built sdpa command, zero otherwise |

### sdpa_grad_supported

```mach
pub fun sdpa_grad_supported(
    dq: *Tensor,
    dk: *Tensor,
    dv: *Tensor,
    q: *Tensor,
    k: *Tensor,
    v: *Tensor,
    dy: *Tensor,
    y: *Tensor,
    lse: *Tensor,
    bias: *Tensor,
    scale: f64,
    visible: usize) u1
```

whether the device supports fused sdpa_grad for the exact command described by these tensor layouts

| Parameter | |
| :--- | :--- |
| `dq` | optional dQ destination tensor or stack descriptor, nil if omitted |
| `dk` | optional dK destination tensor or stack descriptor, nil if omitted |
| `dv` | optional dV destination tensor or stack descriptor, nil if omitted |
| `q` | queries tensor or stack descriptor |
| `k` | keys tensor or stack descriptor |
| `v` | values tensor or stack descriptor |
| `dy` | incoming output gradient tensor or stack descriptor |
| `y` | forward output tensor or stack descriptor |
| `lse` | forward lse tensor or stack descriptor |
| `bias` | optional score bias tensor, nil for none |
| `scale` | finite score scale |
| `visible` | elements of the first query row visible along keys |
| **returns** | one when the device claims the built sdpa_grad command, zero otherwise |

### packed_sdpa_grad_supported

```mach
pub fun packed_sdpa_grad_supported(
    dq: *Tensor,
    dk: *Tensor,
    dv: *Tensor,
    q: *Tensor,
    k: *Tensor,
    v: *Tensor,
    dy: *Tensor,
    y: *Tensor,
    lse: *Tensor,
    starts: *Tensor,
    scale: f64) u1
```

whether the device supports the gradient of packed causal self-attention with equal query and key lengths

| Parameter | |
| :--- | :--- |
| `dq` | optional dQ destination tensor or stack descriptor, nil if omitted |
| `dk` | optional dK destination tensor or stack descriptor, nil if omitted |
| `dv` | optional dV destination tensor or stack descriptor, nil if omitted |
| `q` | queries tensor or stack descriptor |
| `k` | keys tensor or stack descriptor |
| `v` | values tensor or stack descriptor |
| `dy` | incoming output gradient tensor or stack descriptor |
| `y` | forward output tensor or stack descriptor |
| `lse` | forward lse tensor or stack descriptor |
| `starts` | untracked dense int32 [batch, 1..., rows, 1] document starts as in backend.Sdpa |
| `scale` | finite score scale |
| **returns** | one when the device claims the built sdpa_grad command, zero otherwise |

### adaptive

```mach
pub fun adaptive(y: *Tensor, a: *Tensor, b: *Tensor, epsilon: f64, alpha: f64, beta: f64) u1
```

blend an adaptive optimizer direction into a weight or velocity

| Parameter | |
| :--- | :--- |
| `y` | destination |
| `a` | gradient or first moment |
| `b` | running second moment |
| `epsilon` | stabilizer added after the square root |
| `alpha` | signed step multiplier |
| `beta` | previous value multiplier including decay or momentum |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### reduce

```mach
pub fun reduce(op: smll.backend.Reduction, y: *Tensor, x: *Tensor, alpha: f64, beta: f64) u1
```

reduce the axes where x is longer than y. y is right-aligned to x with extent one on reduced axes

| Parameter | |
| :--- | :--- |
| `op` | sum or maximum |
| `y` | destination view |
| `x` | input, reducing along at most one axis after merging contiguous reduced axes |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero when the reduced axes cannot merge |

### contract

```mach
pub fun contract(y: *Tensor, a: *Tensor, b: *Tensor, alpha: f64, beta: f64) u1
```

batched matrix product y = alpha * a b + beta * y over broadcast leading axes, summed over those that y does not have

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped [..., m, n] |
| `a` | left operand shaped [..., m, k] |
| `b` | right operand shaped [..., k, n] |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, or where the axes to sum over do not run on into k in a and b |

### convolve

```mach
pub fun convolve(target: smll.backend.ConvolveTarget, y: *Tensor, a: *Tensor, b: *Tensor, shape: *smll.backend.Convolution, alpha: f64, beta: f64) u1
```

one of the three convolution commands, y = alpha * op(a, b) + beta * y

the shape names the extents of all three operands, and each tensor must have exactly those. rows and columns the
filters read beyond the image are zeros, so nothing about the border is checked against the image

| Parameter | |
| :--- | :--- |
| `target` | output, image or filter |
| `y` | destination view, an output, image or filter bank in turn, apart in storage from both operands |
| `a` | image, or the output for image |
| `b` | filter bank, or the output for filter |
| `shape` | relation of the three operands |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping storage or unsupported work |

### biased_convolve

```mach
pub fun biased_convolve(target: smll.backend.ConvolveTarget, y: *Tensor, a: *Tensor, b: *Tensor, bias: *Tensor, shape: *smll.backend.Convolution, alpha: f64, beta: f64) u1
```

a convolution command that adds a term to every channel it writes, y = alpha * (op(a, b) + bias) + beta * y

| Parameter | |
| :--- | :--- |
| `target` | output or image, or any of the three without a bias |
| `y` | destination view as convolve takes it |
| `a` | first operand as convolve takes it |
| `b` | second operand as convolve takes it |
| `bias` | terms shaped [channels of y, 1, 1], apart in storage from y, or nil for none |
| `shape` | relation of the three operands |
| `alpha` | scale of the result with its bias |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero as convolve or for a bias backend.supports denies for the command |

### pool_max

```mach
pub fun pool_max(y: *Tensor, x: *Tensor, shape: *smll.backend.Convolution, alpha: f64, beta: f64) u1
```

y = alpha * greatest pixel of every window + beta * y

| Parameter | |
| :--- | :--- |
| `y` | destination view, one value for each window |
| `x` | image, apart in storage from y |
| `shape` | windows over the image, with one group for each channel and one input and output in each |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping storage or unsupported work |

### pool_max_grad

```mach
pub fun pool_max_grad(y: *Tensor, x: *Tensor, g: *Tensor, shape: *smll.backend.Convolution, alpha: f64, beta: f64) u1
```

y = alpha * gradient of the image under pool_max + beta * y, each window's gradient divided evenly among its ties

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped like the image and apart in storage from both operands |
| `x` | image |
| `g` | gradient of the greatest pixel of every window |
| `shape` | windows over the image, as pool_max takes it |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes, overlapping storage or unsupported work |

### gather

```mach
pub fun gather(y: *Tensor, table: *Tensor, indices: *Tensor, axis: usize, alpha: f64, beta: f64) u1
```

select elements along one axis by an int32 index tensor laid over the output

y at a coordinate reads table at the same coordinate with the axis replaced by indices there.
indices broadcast through zero strides, so one index vector serves every other axis

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `table` | source of y's rank, equal to y except along the axis |
| `indices` | int32 view shaped like y holding coordinates below the table's extent along the axis |
| `axis` | selected axis |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes |

### scatter

```mach
pub fun scatter(y: *Tensor, source: *Tensor, plan: *Tensor, segments: usize, axis: usize, alpha: f64, beta: f64) u1
```

add slices of a source into distinct destination slices along one axis following a segment plan

the remaining axes merge where both layouts allow, and any that stay separate are looped as
one command per leading coordinate

| Parameter | |
| :--- | :--- |
| `y` | destination, row stride along the axis taken from its layout |
| `source` | tensor of y's rank, equal to y except along the axis |
| `plan` | dense int32 plan of segments destinations, segments + 1 starts and one source coordinate per source slice |
| `segments` | number of distinct destination coordinates |
| `axis` | scattered axis |
| `alpha` | result scale |
| `beta` | previous output scale |
| **returns** | one on submission, zero on incompatible shapes |

### adam

```mach
pub fun adam(y: *Tensor, m: *Tensor, v: *Tensor, g: *Tensor, flag: *Tensor, params: *smll.backend.Adam) u1
```

submit a fused Adam/AdamW update or check over dense equal-count tensors

| Parameter | |
| :--- | :--- |
| `y` | parameter tensor in single or double precision |
| `m` | first moment tensor matching y in count and precision |
| `v` | second moment tensor matching y in count and precision |
| `g` | real gradient tensor matching y in count and no wider than y |
| `flag` | optional dense scalar int32 flag selecting check mode |
| `params` | step parameters, copied by value into the command |
| **returns** | one on submission, zero on incompatible arguments or unsupported work |

### custom

```mach
pub fun custom(k: *smll.backend.Kernel, bindings: *Binding, count: usize, grid: [3]u32, params: ptr, param_len: usize) u1
```

validate tensor bindings, submit a custom compute kernel, and bump versions on non-zero-grid writes

each binding exposes its tensor's whole buffer at byte offset zero, so views pass offsets and strides in params.
storage layout is backend-defined (for example, packed 16-bit words); apart checks element spans only.
write-access non-injective views are checked for zero strides, not overlapping non-zero sliding-window strides

| Parameter | |
| :--- | :--- |
| `k` | compiled kernel on the destination device |
| `bindings` | ordered tensor bindings, nil only when count is zero |
| `count` | binding count, at most MAX_BINDINGS and equal to k.bindings |
| `grid` | workgroup counts along x, y and z; any zero axis is a valid no-op that leaves versions unchanged |
| `params` | raw parameter bytes, nil only when param_len is zero |
| `param_len` | byte length of params, equal to k.param_len |
| **returns** | one on submission, zero on invalid arguments, overlap, unsupported device or dispatch failure |

### argmax

```mach
pub fun argmax(values: *Tensor, indices: *Tensor, x: *Tensor, axis: usize) u1
```

submit argmax along one axis, writing winning values and int32 indices and bumping output versions on success

| Parameter | |
| :--- | :--- |
| `values` | real destination view shaped like x with extent one along axis, apart and injective |
| `indices` | int32 destination view matching values in shape, apart and injective |
| `x` | real input view with rank at least one and axis extent in 1..=0x80000000 |
| `axis` | axis to reduce |
| **returns** | one on submission, zero on invalid views, overlaps, incompatible dtypes or backend failure |

### topk

```mach
pub fun topk(values: *Tensor, indices: *Tensor, x: *Tensor, axis: usize) u1
```

submit top-k selection along one axis, writing descending values and int32 indices and bumping output versions on success

| Parameter | |
| :--- | :--- |
| `values` | real destination view shaped like x with extent k in 1..=x.dims[axis] along axis, apart and injective |
| `indices` | int32 destination view matching values in shape, apart and injective |
| `x` | real input view with rank at least one and axis extent in 1..=0x80000000 |
| `axis` | axis to search |
| **returns** | one on submission, zero on invalid views, overlaps, incompatible dtypes or backend failure |

