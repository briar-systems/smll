[smll](../README.md) / [backend](README.md) / **cpu**

# smll.backend.cpu

matrix kernels over one strided batch, with four-by-eight SIMD tiles for contiguous binary32 rows

Source: [`src/backend/cpu.mach`](../../../src/backend/cpu.mach)

Uses types from [`smll.backend`](../backend.md).

| Functions | |
| :--- | :--- |
| [`scalar`](#scalar) | evaluate a matrix product in storage order with explicit output rounding |
| [`run`](#run) | choose a kernel from the physical layout and the storage precision |
| [`driver`](#driver) | built-in CPU adapter factory |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `HOST` | `smll.backend.Device` | `B.Device{...}` | shared stateless host device for default tapes |

## Functions

### scalar

```mach
pub fun scalar(context: ptr, p: *smll.backend.Command) u1
```

evaluate a matrix product in storage order with explicit output rounding

| Parameter | |
| :--- | :--- |
| `context` | unused |
| `p` | validated product with a zeroed output |
| **returns** | one on completion |

### run

```mach
pub fun run(context: ptr, p: *smll.backend.Command) u1
```

choose a kernel from the physical layout and the storage precision

| Parameter | |
| :--- | :--- |
| `context` | unused |
| `p` | validated product with a zeroed output |
| **returns** | one on completion |

### driver

```mach
pub fun driver() smll.backend.Driver
```

built-in CPU adapter factory

| Parameter | |
| :--- | :--- |
| **returns** | a driver exposing the host at index zero |

