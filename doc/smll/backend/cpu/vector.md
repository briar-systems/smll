[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **vector**

# smll.backend.cpu.vector

what the kernels of a CPU device share about its vector units

Source: [`src/backend/cpu/vector.mach`](../../../../src/backend/cpu/vector.mach)

| Functions | |
| :--- | :--- |
| [`wide`](#wide) | whether the processor runs the wide kernels |
| [`each`](#each) | one value in every lane |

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

