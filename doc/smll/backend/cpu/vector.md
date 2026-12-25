[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **vector**

# smll.backend.cpu.vector

what the kernels of a CPU device share about its vector units

Source: [`src/backend/cpu/vector.mach`](../../../../src/backend/cpu/vector.mach)

| Functions | |
| :--- | :--- |
| [`wide`](#wide) | whether the processor runs the wide kernels |
| [`converts`](#converts) | whether the processor runs the wide kernels that convert half with its own instructions |
| [`each`](#each) | one value in every lane |
| [`choose`](#choose) | lanes of one vector where a comparison holds and of another elsewhere |
| [`horner`](#horner) | one step of a polynomial, from its highest coefficient down |
| [`total`](#total) | sum of the lanes of a vector in binary64 |
| [`highest`](#highest) | greatest of a row of elements and a value before them, passing over nan |

---

## Functions

### wide

```mach
pub fun wide() u1
```

whether the processor runs the wide kernels

| Parameter | |
| :--- | :--- |
| **returns** | one with avx2 and fma |

### converts

```mach
pub fun converts() u1
```

whether the processor runs the wide kernels that convert half with its own instructions. any other leaves half to the
integer operations of narrow

| Parameter | |
| :--- | :--- |
| **returns** | one with f16c beside what wide asks for |

### each

```mach
#[inline("always")]
pub fun each[T, V](x: T) V
```

one value in every lane

| Parameter | |
| :--- | :--- |
| `[T]` | lane type |
| `[V]` | vector of two, four or eight lanes |
| `x` | value |
| **returns** | the vector |

### choose

```mach
#[inline("always")]
pub fun choose[V, U](mask: U, x: V, otherwise: V) V
```

lanes of one vector where a comparison holds and of another elsewhere

| Parameter | |
| :--- | :--- |
| `[V]` | vector |
| `[U]` | vector of unsigned integers of the same shape |
| `mask` | result of a comparison |
| `x` | lanes where it holds |
| `otherwise` | lanes where it does not |
| **returns** | the lanes chosen |

### horner

```mach
#[inline("always")]
pub fun horner[T, V](v: V, x: V, next: f64) V
```

one step of a polynomial, from its highest coefficient down

| Parameter | |
| :--- | :--- |
| `[T]` | lane type |
| `[V]` | vector of T |
| `v` | value so far |
| `x` | variable |
| `next` | following coefficient |
| **returns** | v * x + next |

### total

```mach
#[inline("always")]
pub fun total[T, V, L](v: V) f64
```

sum of the lanes of a vector in binary64

| Parameter | |
| :--- | :--- |
| `[T]` | lane type |
| `[V]` | vector of T |
| `[L]` | array of as many T |
| `v` | lanes |
| **returns** | their sum |

### highest

```mach
#[inline("always")]
pub fun highest[T, V, U, L](z: *T, n: usize, before: T) T
```

greatest of a row of elements and a value before them, passing over nan

| Parameter | |
| :--- | :--- |
| `[T]` | lane type |
| `[V]` | vector of T |
| `[U]` | vector of unsigned integers of the same shape |
| `[L]` | array of as many T |
| `z` | elements, readable up to a whole vector past n |
| `n` | number of elements |
| `before` | value no result is below |
| **returns** | the greatest |

