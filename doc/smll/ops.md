[smll](README.md) / **ops**

# smll.ops

eager differentiable operations. binary operations align trailing axes and expand singleton dimensions

every backward rule is written with these same operations, so it runs on the tape's device and
differentiates again when a backward pass records its own graph

Source: [`src/ops.mach`](../../src/ops.mach)

Uses types from [`smll.backend`](backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Unary`](#unary) | `rec` | elementwise rule for host callbacks with its derivatives |
| [`Binary`](#binary) | `rec` | elementwise binary rule for host callbacks with partial derivatives |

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
| [`matmul`](#matmul) | multiply [..., m, k] by [..., k, n] with broadcast batch axes |
| [`sum`](#sum) | sum all elements |
| [`sum_axis`](#sum_axis) | sum along one dimension and keep that dimension at size one |
| [`detached_max`](#detached_max) | find a detached maximum for numerically stable normalization |
| [`mean`](#mean) | average all elements |
| [`mean_axis`](#mean_axis) | average along one dimension and keep that dimension at size one |
| [`sum_to`](#sum_to) | reduce a broadcast contribution to the shape of x by summing expanded axes |
| [`accumulate`](#accumulate) | add a contribution to the gradient of x during backward |
| [`map`](#map) | apply a scalar function to each logical element, on the host for devices that cannot call it |
| [`zip`](#zip) | apply a binary host rule with right-aligned broadcasting |
| [`scatter_rows`](#scatter_rows) | add rows of a matrix into a zero matrix at the given row numbers, summing repeats |
| [`gather`](#gather) | select matrix rows by index, summing gradients of repeated rows |
| [`concat`](#concat) | join two tensors along one axis, all other extents equal |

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

### scatter_rows

```mach
pub fun scatter_rows(t: *Tape, x: *Tensor, rows: *Tensor, count: usize) *Tensor
```

add rows of a matrix into a zero matrix at the given row numbers, summing repeats

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | source matrix shaped [n, width] |
| `rows` | int32 vector of n destination rows |
| `count` | number of rows in the result |
| **returns** | matrix shaped [count, width] or nil on failure |

### gather

```mach
pub fun gather(t: *Tape, x: *Tensor, rows: *Tensor) *Tensor
```

select matrix rows by index, summing gradients of repeated rows

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | source matrix shaped [rows, width] |
| `rows` | int32 vector of row numbers below x's row count, from T.indices |
| **returns** | matrix shaped [n, width] or nil on failure |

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

