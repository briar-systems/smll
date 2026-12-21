[smll](../README.md) / [backend](README.md) / **cpu**

# smll.backend.cpu

matrix kernels over one strided batch, with four-by-eight SIMD tiles for contiguous binary32 rows

Source: [`src/backend/cpu.mach`](../../../src/backend/cpu.mach)

| Functions | |
| :--- | :--- |
| [`scalar`](#scalar) | evaluate a matrix product in storage order with explicit output rounding |
| [`run`](#run) | choose a kernel from the physical layout and the storage precision |

---

## Functions

### scalar

```mach
pub fun scalar(context: ptr, p: *Product) u1
```

evaluate a matrix product in storage order with explicit output rounding

| Parameter | |
| :--- | :--- |
| `context` | unused |
| `p` | validated product with a zeroed output |
| **returns** | one on completion |

### run

```mach
pub fun run(context: ptr, p: *Product) u1
```

choose a kernel from the physical layout and the storage precision

| Parameter | |
| :--- | :--- |
| `context` | unused |
| `p` | validated product with a zeroed output |
| **returns** | one on completion |

