[smll](../README.md) / [backend](README.md) / **cpu**

# smll.backend.cpu

reference host device. every operation runs over strided rank-four spaces, with four-by-eight SIMD tiles for contiguous binary32 products

Source: [`src/backend/cpu.mach`](../../../src/backend/cpu.mach)

Uses types from [`smll.backend`](../backend.md).

| Functions | |
| :--- | :--- |
| [`scalar`](#scalar) | evaluate any command in coordinate order with one rounding per output |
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
pub fun scalar(context: ptr, c: *smll.backend.Command) u1
```

evaluate any command in coordinate order with one rounding per output

| Parameter | |
| :--- | :--- |
| `context` | unused |
| `c` | validated command |
| **returns** | one on completion, zero for a missing scalar rule |

### run

```mach
pub fun run(context: ptr, c: *smll.backend.Command) u1
```

choose a kernel from the physical layout and the storage precision

| Parameter | |
| :--- | :--- |
| `context` | unused |
| `c` | validated command |
| **returns** | one on completion |

### driver

```mach
pub fun driver() smll.backend.Driver
```

built-in CPU adapter factory

| Parameter | |
| :--- | :--- |
| **returns** | a driver exposing the host at index zero |

