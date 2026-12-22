[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **stage**

# smll.backend.cpu.stage

elements of a command between storage and the precision a CPU kernel computes in, a stage at a time

Source: [`src/backend/cpu/stage.mach`](../../../../src/backend/cpu/stage.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`gather`](#gather) | read elements of any storage no wider than the working precision |
| [`spread`](#spread) | write elements of the working precision into the storage of an output, rounding each once |
| [`native`](#native) | whether storage holds the working precision itself |

---

## Functions

### gather

```mach
#[inline("always")]
pub fun gather[T](v: *smll.backend.View, at: usize, by: usize, n: usize, to: *T)
```

read elements of any storage no wider than the working precision

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `v` | view the elements belong to |
| `at` | first element |
| `by` | elements between neighbours, zero to repeat the first |
| `n` | element count |
| `to` | elements in the working precision |

### spread

```mach
#[inline("always")]
pub fun spread[T](v: *smll.backend.View, at: usize, by: usize, n: usize, from: *T)
```

write elements of the working precision into the storage of an output, rounding each once

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `v` | view of storage no wider than T, or T itself |
| `at` | first element |
| `by` | elements between neighbours |
| `n` | element count |
| `from` | elements to write |

### native

```mach
#[inline("always")]
pub fun native[T](dtype: smll.backend.DType) u1
```

whether storage holds the working precision itself

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `dtype` | representation of the storage |
| **returns** | one when its elements are read and written in place |

