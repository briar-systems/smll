[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **norm**

# smll.backend.cpu.norm

rows normalized to a root mean square of one, or to a mean of zero and a variance of one, in vector lanes

a row belongs to one thread, and is computed in binary32, or in binary64 for a binary64 output. sums add up in a fixed
number of lanes over a span and the spans add up in binary64, so neither the split over threads nor the processor shows
in a result. a row whose squares leave the range of binary32 is computed in binary64 whatever its output

Source: [`src/backend/cpu/norm.mach`](../../../../src/backend/cpu/norm.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here, which takes operands no wider than the precision it is computed in and rows that fill a vector |
| [`evaluate`](#evaluate) | evaluate every output of a command |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether a command is evaluated here, which takes operands no wider than the precision it is computed in and rows that
fill a vector

| Parameter | |
| :--- | :--- |
| `c` | validated norm command |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, n: *smll.backend.Norm)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `n` | normalization parameters from c.kind.norm |

