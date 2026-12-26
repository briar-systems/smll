[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **rotate**

# smll.backend.cpu.rotate

paired rotary turns of (u, v) by (cos, sin), in vector lanes over any strides

each pair computes (u * cos - way * v * sin, v * cos + way * u * sin) in binary32, or in binary64 for a binary64
output, without fused multiply-add contraction. every lane and scalar tail element therefore rounds alike, and neither
the thread split nor the processor shows in a result. 16-bit storage is widened a stage at a time and its outputs are
rounded once. inputs are loaded before storing either half so in-place rotation (y == a) is safe

Source: [`src/backend/cpu/rotate.mach`](../../../../src/backend/cpu/rotate.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here, which takes operands no wider than the precision it is computed in |
| [`evaluate`](#evaluate) | evaluate every output of a command |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether a command is evaluated here, which takes operands no wider than the precision it is computed in

| Parameter | |
| :--- | :--- |
| `c` | validated rotate command |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, inverse: u1)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `inverse` | zero for forward rotation, one for inverse |

