[smll](README.md) / **ops**

# smll.ops

eager differentiable operations. binary operations align trailing axes and expand singleton dimensions

Source: [`src/ops.mach`](../../src/ops.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Unary`](#unary) | `rec` | elementwise operation and local derivative |
| [`Binary`](#binary) | `rec` | elementwise binary rule with partial derivatives |

| Functions | |
| :--- | :--- |
| [`map`](#map) | apply a scalar function to each logical element |
| [`copy`](#copy) | materialize a contiguous differentiable copy |
| [`relu`](#relu) | clamp negative inputs to zero with zero derivative at the origin |
| [`sigmoid`](#sigmoid) | apply the logistic function with sign-dependent scaling |
| [`tanh`](#tanh) | apply the hyperbolic tangent |
| [`exp`](#exp) | compute the natural exponential |
| [`log`](#log) | compute the natural logarithm, preserving IEEE domain results |
| [`sqrt`](#sqrt) | take the principal square root |
| [`zip`](#zip) | apply a binary rule with right-aligned broadcasting |
| [`add`](#add) | add the operands with broadcasting |
| [`sub`](#sub) | subtract the right operand from the left with broadcasting |
| [`mul`](#mul) | multiply corresponding elements with broadcasting |
| [`div`](#div) | divide the left operand by the right with broadcasting |
| [`matmul`](#matmul) | multiply [..., m, k] by [..., k, n] with broadcast batch axes |
| [`sum`](#sum) | sum all elements |
| [`sum_axis`](#sum_axis) | sum along one dimension and keep that dimension at size one |
| [`mean`](#mean) | average all elements |
| [`mean_axis`](#mean_axis) | average along one dimension and keep that dimension at size one |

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

elementwise operation and local derivative

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `fun(f64) f64` | compute the output from one input |
| `derivative` | `fun(f64, f64) f64` | compute the derivative from input and output |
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

elementwise binary rule with partial derivatives

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `fun(f64, f64) f64` | compute the output from both operands |
| `left` | `fun(f64, f64) f64` | partial derivative for the first input |
| `right` | `fun(f64, f64) f64` | partial derivative for the second input |
| `aa` | `fun(f64, f64) f64` | second derivative in the left operand |
| `ab` | `fun(f64, f64) f64` | mixed partial |
| `bb` | `fun(f64, f64) f64` | second derivative in the right operand |

## Functions

### map

```mach
pub fun map(t: *Tape, x: *Tensor, rule: Unary) *Tensor
```

apply a scalar function to each logical element

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
| `rule` | value function and derivative for tracked inputs |
| **returns** | dense output or nil on failure |

### copy

```mach
pub fun copy(t: *Tape, x: *Tensor) *Tensor
```

materialize a contiguous differentiable copy

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | input tensor on this tape |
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

apply the logistic function with sign-dependent scaling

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

### zip

```mach
pub fun zip(t: *Tape, a: *Tensor, b: *Tensor, rule: Binary) *Tensor
```

apply a binary rule with right-aligned broadcasting

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `a` | left operand |
| `b` | right operand |
| `rule` | scalar rule with derivatives for tracked operands |
| **returns** | dense result or nil on failure |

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

