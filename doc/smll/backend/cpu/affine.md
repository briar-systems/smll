[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **affine**

# smll.backend.cpu.affine

rows of a * b + b', in vector lanes over any strides

a row is one multiplication and one addition in binary32, or in binary64 for a binary64 output, and never a fused one.
every lane and every element after the last whole vector is therefore rounded alike, and neither the split over threads
nor the processor shows in a result. the scalar reference computes in binary64, so binary32 rounds once more than it.
16-bit storage is widened a stage at a time and its outputs are rounded once

Source: [`src/backend/cpu/affine.mach`](../../../../src/backend/cpu/affine.mach)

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
| `c` | validated affine command |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |

