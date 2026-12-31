[smll](README.md) / **ops**

# smll.ops

eager differentiable operations. binary operations align trailing axes and expand singleton dimensions

every backward rule is written with these same operations, so it runs on the tape's device and
differentiates again when a backward pass records its own graph

Source: [`src/ops.mach`](../../src/ops.mach)

Uses types from [`smll.backend`](backend.md), [`smll.tensor`](tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Unary`](#unary) | `rec` | elementwise rule for host callbacks with its derivatives |
| [`Binary`](#binary) | `rec` | elementwise binary rule for host callbacks with partial derivatives |
| [`Selection`](#selection) | `rec` | output pair returned by argmax and topk |

| Functions | |
| :--- | :--- |
| [`constant`](#constant) | write a value into every element without a host round trip |
| [`full`](#full) | allocate a tensor filled with one value |
| [`copy`](#copy) | materialize a dense differentiable copy in the tape precision |
| [`cast`](#cast) | convert to another representation, differentiable between real representations |
| [`scale`](#scale) | multiply every element by a constant |
| [`relu`](#relu) | clamp negative inputs to zero with zero derivative at the origin |
| [`sigmoid`](#sigmoid) | apply the logistic function |
| [`tanh`](#tanh) | apply the hyperbolic tangent |
| [`exp`](#exp) | compute the natural exponential |
| [`log`](#log) | compute the natural logarithm, preserving IEEE domain results |
| [`sqrt`](#sqrt) | take the principal square root |
| [`add`](#add) | add the operands with broadcasting |
| [`sub`](#sub) | subtract the right operand from the left with broadcasting |
| [`mul`](#mul) | multiply corresponding elements with broadcasting |
| [`div`](#div) | divide the left operand by the right with broadcasting |
| [`affine`](#affine) | scale and shift a tensor, x * scale + shift, reading and writing it once where the device has the command |
| [`write_affine`](#write_affine) | write x * scale + shift + beta * y over y without recording a gradient, for reverse rules and layers with their own |
| [`rotate`](#rotate) | turn pairs of elements by angles, as rotary position embeddings do |
| [`spreads`](#spreads) | whether a tensor broadcasts to the shape of another |
| [`full_view`](#full_view) | whether x spans every element of its root storage exactly once, allowing axis permutation |
| [`operand`](#operand) | prepare an operand for a forward matrix product or convolution, caching the narrow copy per tape and storage |
| [`matmul`](#matmul) | multiply [..., m, k] by [..., k, n] with broadcast batch axes |
| [`sum`](#sum) | sum all elements |
| [`sum_axis`](#sum_axis) | sum along one dimension and keep that dimension at size one |
| [`detached_max`](#detached_max) | find a detached maximum for numerically stable normalization |
| [`mean`](#mean) | average all elements |
| [`mean_axis`](#mean_axis) | average along one dimension and keep that dimension at size one |
| [`detach`](#detach) | share values without a gradient edge, so later operations treat them as constants |
| [`attach`](#attach) | give a value computed without recording a reverse rule over the inputs it depends on |
| [`attach_reading`](#attach_reading) | attach a rule that states whose values it reads, as tensor.record_reading takes it |
| [`greater`](#greater) | one where a exceeds b, otherwise zero, as a constant mask with broadcasting |
| [`sign`](#sign) | minus one, zero or one by the sign of each element, as a constant |
| [`abs`](#abs) | take absolute values with zero derivative at the origin |
| [`where`](#where) | select a at one and b at zero, ignoring non-finite values in the unselected operand |
| [`masked_fill`](#masked_fill) | replace elements selected by a constant mask |
| [`maximum`](#maximum) | elementwise maximum with broadcasting, splitting the gradient evenly at ties |
| [`minimum`](#minimum) | elementwise minimum with broadcasting, splitting the gradient evenly at ties |
| [`clamp`](#clamp) | limit elements to a closed interval, passing the gradient through on the interval including its ends |
| [`tied`](#tied) | share of a gradient every element receives along one axis, even among those a maximum is not above, a symmetric subgradient |
| [`max_axis`](#max_axis) | maximum along one dimension, keeping it at size one, with the gradient split evenly among ties |
| [`min_axis`](#min_axis) | minimum along one dimension, keeping it at size one, with the gradient split evenly among ties |
| [`silu`](#silu) | apply the sigmoid linear unit, x times the logistic function of x |
| [`leaky_relu`](#leaky_relu) | apply the leaky rectifier: x where it is positive and slope times x elsewhere, zero included |
| [`elu`](#elu) | apply the exponential linear unit: x where it is positive and alpha (exp(x) - 1) elsewhere |
| [`softplus`](#softplus) | apply the smooth rectifier ln(1 + exp(x)) as max(x, 0) + ln(1 + exp(-\|x\|)) so no precision overflows |
| [`gelu`](#gelu) | apply the Gaussian error linear unit in its tanh approximation |
| [`erf`](#erf) | approximate the error function and differentiate with its analytic Gaussian derivative |
| [`gelu_erf`](#gelu_erf) | apply x times the normal distribution function at x, the GELU used by BERT and Whisper |
| [`sum_to`](#sum_to) | reduce a broadcast contribution to the shape of x by summing expanded axes |
| [`accumulate`](#accumulate) | add a contribution to the gradient of x during backward |
| [`give`](#give) | add a contribution that its rule gives away, so that its storage can become the gradient without a copy |
| [`accumulate_affine`](#accumulate_affine) | add c * scale + shift to the gradient of x, in the one pass that writes it unless the backward pass is recorded |
| [`accumulate_product`](#accumulate_product) | add the product of a contribution and a factor to a gradient without a buffer for the product |
| [`merge_gradient`](#merge_gradient) | merge a dense local gradient into its persistent parameter, unscaling before accumulation |
| [`gradient_type`](#gradient_type) | precision for a new gradient buffer when t runs backward |
| [`map`](#map) | apply a scalar function to each logical element, on the host for devices that cannot call it |
| [`zip`](#zip) | apply a binary host rule with right-aligned broadcasting |
| [`index_select`](#index_select) | select slices along any axis by index, summing gradients of repeated indices in a fixed order |
| [`scatter_add`](#scatter_add) | add slices of source into x at indexed coordinates along one axis, summing repeats |
| [`gather`](#gather) | select rows of a tensor by index, summing gradients of repeated rows |
| [`scatter_rows`](#scatter_rows) | add rows of a tensor into a zero tensor at the given row numbers, summing repeats |
| [`take_along`](#take_along) | pick one element per position along an axis, as numpy take_along_axis, summing repeated gradients |
| [`join`](#join) | join tensors along one axis, all other extents equal |
| [`concat`](#concat) | join two tensors along one axis, all other extents equal |
| [`stack`](#stack) | stack equally shaped tensors along a new axis |
| [`select`](#select) | view one coordinate of an axis with that axis removed, sharing values and gradients |
| [`split`](#split) | split along one axis into consecutive views that share values and gradients |
| [`argmax`](#argmax) | largest value and its first index along one axis, detached from the tape |
| [`topk`](#topk) | top k values and their indices in descending order along one axis, detached from the tape |

---

## Types

### Unary

```mach
pub rec Unary {
    value:      fun(f64) f64;
    derivative: fun(f64, f64) f64;
    second:     fun(f64, f64) f64;
}
```

elementwise rule for host callbacks with its derivatives

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `fun(f64) f64` | compute the output from one input |
| `derivative` | `fun(f64, f64) f64` | derivative from input and output |
| `second` | `fun(f64, f64) f64` | second derivative from input and output, required for Hessian products |

### Binary

```mach
pub rec Binary {
    value: fun(f64, f64) f64;
    left:  fun(f64, f64) f64;
    right: fun(f64, f64) f64;
    aa:    fun(f64, f64) f64;
    ab:    fun(f64, f64) f64;
    bb:    fun(f64, f64) f64;
}
```

elementwise binary rule for host callbacks with partial derivatives

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `fun(f64, f64) f64` | compute the output from both operands |
| `left` | `fun(f64, f64) f64` | partial derivative for the first input |
| `right` | `fun(f64, f64) f64` | partial derivative for the second input |
| `aa` | `fun(f64, f64) f64` | second derivative in the left operand |
| `ab` | `fun(f64, f64) f64` | mixed partial |
| `bb` | `fun(f64, f64) f64` | second derivative in the right operand |

### Selection

```mach
pub rec Selection {
    values:  *Tensor;
    indices: *Tensor;
}
```

output pair returned by argmax and topk

| Field | Type | |
| :--- | :--- | :--- |
| `values` | `*Tensor` | detached tensor of winning values in the input precision |
| `indices` | `*Tensor` | detached int32 tensor of winning coordinates along the selected axis |

## Functions

### constant

```mach
pub fun constant(t: *Tape, v: f64) *Tensor
```

write a value into every element without a host round trip

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `v` | value of every element |
| **returns** | untracked scalar or nil on failure |

### full

```mach
pub fun full(t: *Tape, dims: *usize, rank: usize, v: f64) *Tensor
```

allocate a tensor filled with one value

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `dims` | pointer to rank positive dimensions, nil for a scalar |
| `rank` | number of dimensions |
| `v` | value of every element |
| **returns** | untracked tensor or nil on failure |

### copy

```mach
pub fun copy(t: *Tape, x: *Tensor) *Tensor
```

materialize a dense differentiable copy in the tape precision

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### cast

```mach
pub fun cast(t: *Tape, x: *Tensor, dtype: smll.backend.DType) *Tensor
```

convert to another representation, differentiable between real representations

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `dtype` | representation of the result |
| **returns** | dense tensor or nil on failure |

### scale

```mach
pub fun scale(t: *Tape, x: *Tensor, k: f64) *Tensor
```

multiply every element by a constant

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `k` | finite factor |
| **returns** | dense tensor or nil on failure |

### relu

```mach
pub fun relu(t: *Tape, x: *Tensor) *Tensor
```

clamp negative inputs to zero with zero derivative at the origin

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### sigmoid

```mach
pub fun sigmoid(t: *Tape, x: *Tensor) *Tensor
```

apply the logistic function

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### tanh

```mach
pub fun tanh(t: *Tape, x: *Tensor) *Tensor
```

apply the hyperbolic tangent

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### exp

```mach
pub fun exp(t: *Tape, x: *Tensor) *Tensor
```

compute the natural exponential

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### log

```mach
pub fun log(t: *Tape, x: *Tensor) *Tensor
```

compute the natural logarithm, preserving IEEE domain results

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### sqrt

```mach
pub fun sqrt(t: *Tape, x: *Tensor) *Tensor
```

take the principal square root

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### add

```mach
pub fun add(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

add the operands with broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| **returns** | dense tensor or nil on failure |

### sub

```mach
pub fun sub(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

subtract the right operand from the left with broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| **returns** | dense tensor or nil on failure |

### mul

```mach
pub fun mul(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

multiply corresponding elements with broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| **returns** | dense tensor or nil on failure |

### div

```mach
pub fun div(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

divide the left operand by the right with broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| **returns** | dense tensor or nil on failure |

### affine

```mach
pub fun affine(t: *Tape, x: *Tensor, scale: *Tensor, shift: *Tensor) *Tensor
```

scale and shift a tensor, x * scale + shift, reading and writing it once where the device has the command

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `scale` | factors whose shape broadcasts to that of x |
| `shift` | terms of the same shape as scale |
| **returns** | dense tensor shaped like x or nil on failure |

### write_affine

```mach
pub fun write_affine(y: *Tensor, x: *Tensor, scale: *Tensor, shift: *Tensor, beta: f64) u1
```

write x * scale + shift + beta * y over y without recording a gradient, for reverse rules and layers with their own

| Parameter | |
| :--- | :--- |
| `y` | dense tensor of the shape of x, which no gradient has read |
| `x` | input on the tape of y |
| `scale` | factors whose shape broadcasts to that of x |
| `shift` | terms of the same shape as scale |
| `beta` | factor of the previous values, zero to overwrite them unread |
| **returns** | one on success, zero with the error on the tape of y |

### rotate

```mach
pub fun rotate(t: *Tape, x: *Tensor, turns: *Tensor) *Tensor
```

turn pairs of elements by angles, as rotary position embeddings do

element i of the first half of the last axis and element i of the second are one pair (a, b), which becomes
(a cos - b sin, b cos + a sin) for angle i, where turns holds cosines in its first half and sines in its second

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor whose last axis is even, of a rank below T.MAX_RANK |
| `turns` | cosines then sines along the last axis, without a gradient, matching the last axis of x and broadcasting to its others |
| **returns** | dense tensor shaped like x or nil on failure |

### spreads

```mach
pub fun spreads(x: *Tensor, y: *Tensor) u1
```

whether a tensor broadcasts to the shape of another

| Parameter | |
| :--- | :--- |
| `x` | tensor to stretch |
| `y` | tensor with the shape to reach |
| **returns** | one when every axis of x has the extent of y there or one, and y has no fewer axes |

### full_view

```mach
pub fun full_view(x: *Tensor) u1
```

whether x spans every element of its root storage exactly once, allowing axis permutation

| Parameter | |
| :--- | :--- |
| `x` | live tensor |
| **returns** | one when x covers its root storage with no slice or broadcast |

### operand

```mach
pub fun operand(t: *Tape, x: *Tensor) *Tensor
```

prepare an operand for a forward matrix product or convolution, caching the narrow copy per tape and storage

| Parameter | |
| :--- | :--- |
| `t` | tape selecting the product precision |
| `x` | operand on t |
| **returns** | x or its differentiable narrow copy, nil on failure |

### matmul

```mach
pub fun matmul(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

multiply [..., m, k] by [..., k, n] with broadcast batch axes

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| **returns** | dense [..., m, n] result or nil on failure |

### sum

```mach
pub fun sum(t: *Tape, x: *Tensor) *Tensor
```

sum all elements

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | scalar or nil on failure |

### sum_axis

```mach
pub fun sum_axis(t: *Tape, x: *Tensor, axis: usize) *Tensor
```

sum along one dimension and keep that dimension at size one

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | zero-based dimension to reduce |
| **returns** | reduced tensor or nil on failure |

### detached_max

```mach
pub fun detached_max(t: *Tape, x: *Tensor, axis: usize) *Tensor
```

find a detached maximum for numerically stable normalization

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | input tensor |
| `axis` | dimension to collapse to size one |
| **returns** | maxima without a gradient edge, or nil on failure |

### mean

```mach
pub fun mean(t: *Tape, x: *Tensor) *Tensor
```

average all elements

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | scalar or nil on failure |

### mean_axis

```mach
pub fun mean_axis(t: *Tape, x: *Tensor, axis: usize) *Tensor
```

average along one dimension and keep that dimension at size one

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | zero-based dimension to reduce |
| **returns** | reduced tensor or nil on failure |

### detach

```mach
pub fun detach(t: *Tape, x: *Tensor) *Tensor
```

share values without a gradient edge, so later operations treat them as constants

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | input tensor on this tape |
| **returns** | untracked view of the same elements, x itself when untracked, or nil on failure |

### attach

```mach
pub fun attach(t: *Tape, value: *Tensor, a: *Tensor, b: *Tensor, context: ptr, pull: fun(*Node)) *Tensor
```

give a value computed without recording a reverse rule over the inputs it depends on

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `value` | untracked result, for example computed from detached inputs |
| `a` | first input the rule differentiates |
| `b` | optional second input |
| `context` | state valid through backward |
| `pull` | rule adding input gradients with differentiable operations |
| **returns** | tracked copy of value when an input is tracked, otherwise value, or nil on failure |

### attach_reading

```mach
pub fun attach_reading(t: *Tape, value: *Tensor, a: *Tensor, b: *Tensor, context: ptr, pull: fun(*Node), reads: smll.tensor.Reads) *Tensor
```

attach a rule that states whose values it reads, as tensor.record_reading takes it

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `value` | untracked result, for example computed from detached inputs |
| `a` | first input the rule differentiates |
| `b` | optional second input |
| `context` | state valid through backward. name every tensor in it that the rule reads through tensor.also_reads |
| `pull` | rule adding input gradients with differentiable operations |
| `reads` | which of the result, a and b the rule reads |
| **returns** | tracked copy of value when an input is tracked, otherwise value, or nil on failure |

### greater

```mach
pub fun greater(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

one where a exceeds b, otherwise zero, as a constant mask with broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `a` | left operand |
| `b` | right operand |
| **returns** | untracked mask or nil on failure |

### sign

```mach
pub fun sign(t: *Tape, x: *Tensor) *Tensor
```

minus one, zero or one by the sign of each element, as a constant

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | input tensor on this tape |
| **returns** | untracked tensor or nil on failure |

### abs

```mach
pub fun abs(t: *Tape, x: *Tensor) *Tensor
```

take absolute values with zero derivative at the origin

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### where

```mach
pub fun where(t: *Tape, mask: *Tensor, a: *Tensor, b: *Tensor) *Tensor
```

select a at one and b at zero, ignoring non-finite values in the unselected operand. fractional masks interpolate

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `mask` | real weights in [0, 1], broadcast against both operands and never differentiated |
| `a` | operand chosen by one |
| `b` | operand chosen by zero |
| **returns** | dense tensor of the broadcast shape or nil on failure |

### masked_fill

```mach
pub fun masked_fill(t: *Tape, x: *Tensor, mask: *Tensor, value: f64) *Tensor
```

replace elements selected by a constant mask

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `mask` | zero to keep and one to replace, broadcast against x |
| `value` | replacement, which may be infinite |
| **returns** | dense tensor or nil on failure |

### maximum

```mach
pub fun maximum(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

elementwise maximum with broadcasting, splitting the gradient evenly at ties

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | finite left operand |
| `b` | finite right operand |
| **returns** | dense tensor or nil on failure |

### minimum

```mach
pub fun minimum(t: *Tape, a: *Tensor, b: *Tensor) *Tensor
```

elementwise minimum with broadcasting, splitting the gradient evenly at ties

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | finite left operand |
| `b` | finite right operand |
| **returns** | dense tensor or nil on failure |

### clamp

```mach
pub fun clamp(t: *Tape, x: *Tensor, lo: f64, hi: f64) *Tensor
```

limit elements to a closed interval, passing the gradient through on the interval including its ends

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | finite input tensor on this tape |
| `lo` | lower bound |
| `hi` | upper bound, at least lo |
| **returns** | dense tensor or nil on failure |

### tied

```mach
pub fun tied(t: *Tape, x: *Tensor, best: *Tensor, axis: usize) *Tensor
```

share of a gradient every element receives along one axis, even among those a maximum is not above, a symmetric
subgradient

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | elements, untracked |
| `best` | their maximum along the axis, untracked |
| `axis` | axis of the maximum |
| **returns** | tensor shaped like x that sums to one along the axis, or nil on failure |

### max_axis

```mach
pub fun max_axis(t: *Tape, x: *Tensor, axis: usize) *Tensor
```

maximum along one dimension, keeping it at size one, with the gradient split evenly among ties

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | zero-based dimension to reduce |
| **returns** | reduced tensor or nil on failure |

### min_axis

```mach
pub fun min_axis(t: *Tape, x: *Tensor, axis: usize) *Tensor
```

minimum along one dimension, keeping it at size one, with the gradient split evenly among ties

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | zero-based dimension to reduce |
| **returns** | reduced tensor or nil on failure |

### silu

```mach
pub fun silu(t: *Tape, x: *Tensor) *Tensor
```

apply the sigmoid linear unit, x times the logistic function of x

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### leaky_relu

```mach
pub fun leaky_relu(t: *Tape, x: *Tensor, slope: f64) *Tensor
```

apply the leaky rectifier: x where it is positive and slope times x elsewhere, zero included

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `slope` | factor on the inputs that are not positive, 0.01 in PyTorch's LeakyReLU |
| **returns** | dense tensor or nil on failure |

### elu

```mach
pub fun elu(t: *Tape, x: *Tensor, alpha: f64) *Tensor
```

apply the exponential linear unit: x where it is positive and alpha (exp(x) - 1) elsewhere

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `alpha` | what large negative inputs approach the negative of, 1 in PyTorch's ELU |
| **returns** | dense tensor or nil on failure |

### softplus

```mach
pub fun softplus(t: *Tape, x: *Tensor) *Tensor
```

apply the smooth rectifier ln(1 + exp(x)) as max(x, 0) + ln(1 + exp(-|x|)) so no precision overflows

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### gelu

```mach
pub fun gelu(t: *Tape, x: *Tensor) *Tensor
```

apply the Gaussian error linear unit in its tanh approximation

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### erf

```mach
pub fun erf(t: *Tape, x: *Tensor) *Tensor
```

approximate the error function and differentiate with its analytic Gaussian derivative

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### gelu_erf

```mach
pub fun gelu_erf(t: *Tape, x: *Tensor) *Tensor
```

apply x times the normal distribution function at x, the GELU used by BERT and Whisper

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| **returns** | dense tensor or nil on failure |

### sum_to

```mach
pub fun sum_to(t: *Tape, c: *Tensor, x: *Tensor) *Tensor
```

reduce a broadcast contribution to the shape of x by summing expanded axes

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `c` | tensor whose shape is a broadcast of x's shape |
| `x` | tensor giving the target shape |
| **returns** | tensor shaped like x, c itself when the shapes already match, or nil on failure |

### accumulate

```mach
pub fun accumulate(x: *Tensor, c: *Tensor)
```

add a contribution to the gradient of x during backward

c is reduced over any axes it broadcasts x along, or expanded along any axes x broadcasts it along.
while the running pass records its graph the gradient is replaced by a new tensor, otherwise it is
updated in place. a missing contribution or untracked x does nothing

| Parameter | |
| :--- | :--- |
| `x` | tensor whose gradient grows, possibly a view |
| `c` | contribution on the tape running backward, nil after an earlier failure |

### give

```mach
pub fun give(x: *Tensor, c: *Tensor)
```

add a contribution that its rule gives away, so that its storage can become the gradient without a copy

a rule may give what it computed or the gradient of its output, as long as it reads neither that tensor nor another
view of it afterwards. the storage is taken over by the first contribution to a gradient of the same size and
precision on the same tape. any other contribution is added as accumulate adds it

| Parameter | |
| :--- | :--- |
| `x` | tensor whose gradient grows, possibly a view |
| `c` | contribution on the tape running backward, nil after an earlier failure |

### accumulate_affine

```mach
pub fun accumulate_affine(x: *Tensor, c: *Tensor, scale: *Tensor, shift: *Tensor)
```

add c * scale + shift to the gradient of x, in the one pass that writes it unless the backward pass is recorded

| Parameter | |
| :--- | :--- |
| `x` | tensor whose gradient grows, ignored when it tracks none |
| `c` | tensor of the shape of x on the tape of the backward pass |
| `scale` | factors whose shape broadcasts to that of c |
| `shift` | terms of the same shape as scale |

### accumulate_product

```mach
pub fun accumulate_product(x: *Tensor, c: *Tensor, factor: *Tensor)
```

add the product of a contribution and a factor to a gradient without a buffer for the product

| Parameter | |
| :--- | :--- |
| `x` | tensor whose gradient grows |
| `c` | contribution shaped like x, or nil after a failure |
| `factor` | tensor spreading over x |

### merge_gradient

```mach
pub fun merge_gradient(x: *Tensor, g: *Tensor, scale: f64) u1
```

merge a dense local gradient into its persistent parameter, unscaling before accumulation

| Parameter | |
| :--- | :--- |
| `x` | dense source of a binding |
| `g` | corresponding local gradient from the completed sweep |
| `scale` | seed multiplier used in that sweep |
| **returns** | one on success, zero on allocation or device failure |

### gradient_type

```mach
pub fun gradient_type(t: *Tape, x: *Tensor) smll.backend.DType
```

precision for a new gradient buffer when t runs backward

backward can reuse an exclusive buffer of another precision across passes. to inspect the current
gradient, call tensor.gradient(x) and read its store.buffer.dtype only if the result is non-nil

| Parameter | |
| :--- | :--- |
| `t` | tape running backward |
| `x` | tracked tensor receiving a gradient |
| **returns** | allocation precision for x's gradient |

### map

```mach
pub fun map(t: *Tape, x: *Tensor, rule: Unary) *Tensor
```

apply a scalar function to each logical element, on the host for devices that cannot call it

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `rule` | value function and derivative for tracked inputs |
| **returns** | dense output or nil on failure |

### zip

```mach
pub fun zip(t: *Tape, a: *Tensor, b: *Tensor, rule: Binary) *Tensor
```

apply a binary host rule with right-aligned broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| `rule` | scalar rule with derivatives for tracked operands |
| **returns** | dense result or nil on failure |

### index_select

```mach
pub fun index_select(t: *Tape, x: *Tensor, axis: usize, indices: *Tensor) *Tensor
```

select slices along any axis by index, summing gradients of repeated indices in a fixed order

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | axis to index |
| `indices` | int32 vector of coordinates below x's extent along the axis, from T.indices |
| **returns** | tensor shaped like x with the axis replaced by the index count, or nil on failure |

### scatter_add

```mach
pub fun scatter_add(t: *Tape, x: *Tensor, axis: usize, indices: *Tensor, source: *Tensor) *Tensor
```

add slices of source into x at indexed coordinates along one axis, summing repeats

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | base tensor |
| `axis` | axis to scatter along |
| `indices` | int32 vector of destination coordinates below x's extent along the axis |
| `source` | tensor shaped like x except one slice per index along the axis |
| **returns** | new tensor shaped like x or nil on failure, rejecting out-of-range indices |

### gather

```mach
pub fun gather(t: *Tape, x: *Tensor, rows: *Tensor) *Tensor
```

select rows of a tensor by index, summing gradients of repeated rows

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | source shaped [rows, ...] |
| `rows` | int32 vector of row numbers below x's row count, from T.indices |
| **returns** | tensor shaped [n, ...] or nil on failure |

### scatter_rows

```mach
pub fun scatter_rows(t: *Tape, x: *Tensor, rows: *Tensor, count: usize) *Tensor
```

add rows of a tensor into a zero tensor at the given row numbers, summing repeats

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | source shaped [n, ...] |
| `rows` | int32 vector of n destination rows below count |
| `count` | number of rows in the result |
| **returns** | tensor shaped [count, ...] or nil on failure |

### take_along

```mach
pub fun take_along(t: *Tape, x: *Tensor, axis: usize, indices: *Tensor) *Tensor
```

pick one element per position along an axis, as numpy take_along_axis, summing repeated gradients

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `axis` | axis the indices address |
| `indices` | int32 tensor of x's rank, equal to x except along the axis, values below x's extent there |
| **returns** | tensor shaped like indices or nil on failure |

### join

```mach
pub fun join(t: *Tape, xs: **Tensor, count: usize, axis: usize) *Tensor
```

join tensors along one axis, all other extents equal

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `xs` | pointer to count inputs |
| `count` | positive number of inputs |
| `axis` | axis to join along |
| **returns** | dense tensor or nil on failure |

### concat

```mach
pub fun concat(t: *Tape, a: *Tensor, b: *Tensor, axis: usize) *Tensor
```

join two tensors along one axis, all other extents equal

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | leading part |
| `b` | trailing part |
| `axis` | axis to join along |
| **returns** | dense tensor or nil on failure |

### stack

```mach
pub fun stack(t: *Tape, xs: **Tensor, count: usize, axis: usize) *Tensor
```

stack equally shaped tensors along a new axis

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `xs` | pointer to count inputs of one shape |
| `count` | positive number of inputs |
| `axis` | position of the new axis, at most the input rank |
| **returns** | dense tensor with the new axis of length count, or nil on failure |

### select

```mach
pub fun select(t: *Tape, x: *Tensor, axis: usize, index: usize) *Tensor
```

view one coordinate of an axis with that axis removed, sharing values and gradients

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result |
| `x` | input tensor on this tape |
| `axis` | axis to remove |
| `index` | coordinate along the axis |
| **returns** | view of rank one less or nil on failure |

### split

```mach
pub fun split(t: *Tape, x: *Tensor, axis: usize, sizes: *usize, count: usize, out: **Tensor) u1
```

split along one axis into consecutive views that share values and gradients

| Parameter | |
| :--- | :--- |
| `t` | tape owning the results |
| `x` | input tensor on this tape |
| `axis` | axis to split |
| `sizes` | pointer to count positive lengths summing to x's extent along the axis |
| `count` | number of pieces |
| `out` | pointer to count writable results |
| **returns** | one on success, zero with the error on the tape |

### argmax

```mach
pub fun argmax(t: *Tape, x: *Tensor, axis: usize) Selection
```

largest value and its first index along one axis, detached from the tape

| Parameter | |
| :--- | :--- |
| `t` | tape owning the results |
| `x` | real input tensor on this tape with rank at least one and axis extent in 1..=0x80000000 |
| `axis` | axis to reduce |
| **returns** | pair of detached tensors keeping x's precision for values and int32 for indices, zeroed on failure |

### topk

```mach
pub fun topk(t: *Tape, x: *Tensor, axis: usize, k: usize) Selection
```

top k values and their indices in descending order along one axis, detached from the tape

| Parameter | |
| :--- | :--- |
| `t` | tape owning the results |
| `x` | real input tensor on this tape with rank at least one and axis extent in 1..=0x80000000 |
| `axis` | axis to search |
| `k` | number of ranks in 1..=x.dims[axis] |
| **returns** | pair of detached tensors keeping x's precision for values and int32 for indices, zeroed on failure |

