[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **exponential**

# smll.backend.cpu.exponential

the exponential in vector lanes, for binary32 and binary64

with n the integer nearest to x / ln 2, e^x is 2^n times e^r for r = x - n ln 2. a Taylor polynomial gives e^r - 1, and
its first term left out is below the rounding of the lanes. every function here takes the same steps on every
processor, without a fused one, and keeps a nan

below, flushed and less_one take only arguments up to zero, where they are cheaper than full

Source: [`src/backend/cpu/exponential.mach`](../../../../src/backend/cpu/exponential.mach)

| Functions | |
| :--- | :--- |
| [`full`](#full) | e raised to any argument: infinity past the largest number, subnormal and then zero below the least normal one |
| [`below`](#below) | e raised to an argument of two parts, no greater than zero |
| [`flushed`](#flushed) | e raised to an argument no greater than zero, where results below the normal numbers do not matter |
| [`less_one`](#less_one) | e raised to an argument no greater than zero, less one, which is as accurate next to zero as anywhere else |

---

## Functions

### full

```mach
#[inline("always")]
pub fun full[T, V, U](x: V) V
```

e raised to any argument: infinity past the largest number, subnormal and then zero below the least normal one

| Parameter | |
| :--- | :--- |
| `[T]` | f32 or f64 |
| `[V]` | vector of T |
| `[U]` | vector of unsigned integers as wide as T |
| `x` | argument |
| **returns** | e^x within one unit in the last place |

### below

```mach
#[inline("always")]
pub fun below[T, V, U](x: V, rest: V) V
```

e raised to an argument of two parts, no greater than zero

| Parameter | |
| :--- | :--- |
| `[T]` | f32 or f64 |
| `[V]` | vector of T |
| `[U]` | vector of unsigned integers as wide as T |
| `x` | argument, at most zero |
| `rest` | what the lanes of x leave out of it, less than one |
| **returns** | e^(x + rest), subnormal and then zero below the least normal number |

### flushed

```mach
#[inline("always")]
pub fun flushed[T, V, U](x: V) V
```

e raised to an argument no greater than zero, where results below the normal numbers do not matter

| Parameter | |
| :--- | :--- |
| `[T]` | f32 or f64 |
| `[V]` | vector of T |
| `[U]` | vector of unsigned integers as wide as T |
| `x` | argument, at most zero |
| **returns** | e^x, and zero in place of a subnormal |

### less_one

```mach
#[inline("always")]
pub fun less_one[T, V, U](x: V) V
```

e raised to an argument no greater than zero, less one, which is as accurate next to zero as anywhere else

| Parameter | |
| :--- | :--- |
| `[T]` | f32 or f64 |
| `[V]` | vector of T |
| `[U]` | vector of unsigned integers as wide as T |
| `x` | argument, at most zero |
| **returns** | e^x - 1 |

