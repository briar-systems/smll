[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **packed**

# smll.backend.cpu.packed

products of dense activation rows with packed weight rows, decoding each block of weights where it is used

a block is decoded once for up to four activation rows. every output sums its blocks in order in the same lanes
whatever rows share the decoding, so the result does not depend on how a caller splits the output

Source: [`src/backend/cpu/packed.mach`](../../../../src/backend/cpu/packed.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether evaluate computes a command |
| [`evaluate`](#evaluate) | compute a covered command in vector lanes |
| [`dot`](#dot) | one output of any precision, decoding a weight at a time and summing in binary64 |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether evaluate computes a command

| Parameter | |
| :--- | :--- |
| `c` | validated command |
| **returns** | one for a packed product of binary32 activations into a binary32 output, rows along the third axis |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command)
```

compute a covered command in vector lanes

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |

### dot

```mach
pub fun dot(c: *smll.backend.Command, a: usize, b: usize) f64
```

one output of any precision, decoding a weight at a time and summing in binary64

| Parameter | |
| :--- | :--- |
| `c` | validated q4 or q8 command |
| `a` | first activation |
| `b` | first scale word |
| **returns** | unblended output |

