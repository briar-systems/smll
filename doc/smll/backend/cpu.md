[smll](../README.md) / [backend](README.md) / **cpu**

# smll.backend.cpu

reference host device. every operation runs over strided rank-four spaces, with packed register-tiled kernels for products
and typed rows for elementwise work and reductions, in vector lanes where a row is contiguous

HOST runs every command on the calling thread. a device opened through a driver owns a pool of workers and
splits large commands over disjoint ranges of the output space, so each output is computed exactly as on HOST.
host callbacks of unary and binary commands may then run on several threads at once

Source: [`src/backend/cpu.mach`](../../../src/backend/cpu.mach)

Uses types from [`smll.backend`](../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | options for CPU devices opened through a driver |

| Functions | |
| :--- | :--- |
| [`scalar`](#scalar) | evaluate any command in coordinate order with one rounding per output |
| [`run`](#run) | choose a kernel from the physical layout and the storage precision, splitting large commands over the device's workers |
| [`driver`](#driver) | built-in CPU adapter factory using every hardware thread |
| [`configured`](#configured) | CPU adapter factory with explicit options |
| [`threads`](#threads) | threads a CPU device runs each large command on |

---

## Variables

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `HOST` | `smll.backend.Device` | `B.Device{...}` | shared host device for default tapes, running every command on the calling thread |

## Types

### Config

```mach
pub rec Config {
    threads: usize;
}
```

options for CPU devices opened through a driver

| Field | Type | |
| :--- | :--- | :--- |
| `threads` | `usize` | threads sharing each large command, counting the caller, zero for the hardware concurrency |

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

choose a kernel from the physical layout and the storage precision, splitting large commands over the device's workers

| Parameter | |
| :--- | :--- |
| `context` | nil to run on the calling thread, or the state of an opened device |
| `c` | validated command |
| **returns** | one on completion, zero for a missing scalar rule or failed HOST scratch allocation |

### driver

```mach
pub fun driver() smll.backend.Driver
```

built-in CPU adapter factory using every hardware thread

| Parameter | |
| :--- | :--- |
| **returns** | a driver exposing the host at index zero |

### configured

```mach
pub fun configured(config: *Config) smll.backend.Driver
```

CPU adapter factory with explicit options. where the target refuses threads the device runs on the calling thread

| Parameter | |
| :--- | :--- |
| `config` | options read during open, nil for defaults |
| **returns** | a driver exposing the host at index zero |

### threads

```mach
pub fun threads(d: *smll.backend.Device) usize
```

threads a CPU device runs each large command on

| Parameter | |
| :--- | :--- |
| `d` | HOST or a device opened through a CPU driver |
| **returns** | one for HOST, otherwise the threads that started, counting the caller |

