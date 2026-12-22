[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **softmax**

# smll.backend.cpu.softmax

rows of probabilities, their gradient and the sparse cross-entropy built on them, in vector lanes

a row belongs to one thread, and is computed in binary32, or in binary64 for a binary64 output. exponentials add up in
a fixed number of lanes over a span and the spans add up in binary64, so neither the split over threads nor the
processor shows in a result

Source: [`src/backend/cpu/softmax.mach`](../../../../src/backend/cpu/softmax.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here, which takes operands no wider than the precision it is computed in and rows that fill a vector, since the scalar reference is faster over shorter ones |
| [`evaluate`](#evaluate) | evaluate every output of a command |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether a command is evaluated here, which takes operands no wider than the precision it is computed in and rows that
fill a vector, since the scalar reference is faster over shorter ones

| Parameter | |
| :--- | :--- |
| `c` | validated command |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |

