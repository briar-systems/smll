[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **dot**

# smll.backend.cpu.dot

sums of products whose outputs share neither operand, such as the dot products of matching rows, in vector lanes over
any strides. a sum of 16-bit elements into a wider output is computed here too, as a product with one

a product and an addition round in binary32, or in binary64 for a binary64 output, and never as a fused one. BLOCK
additions are the most a lane makes before its sum moves to binary64, so the error of a long sum stays that of a short
one. neither the split over threads nor the processor shows in a result

Source: [`src/backend/cpu/dot.mach`](../../../../src/backend/cpu/dot.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here, which takes operands no wider than the precision it is computed in |
| [`evaluate`](#evaluate) | evaluate every output of a command |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command, paired: u1) u1
```

whether a command is evaluated here, which takes operands no wider than the precision it is computed in

| Parameter | |
| :--- | :--- |
| `c` | validated product or sum command |
| `paired` | one for product, zero for sum |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, paired: u1)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `paired` | one for product, zero for sum |

