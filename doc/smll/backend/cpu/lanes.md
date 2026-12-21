[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **lanes**

# smll.backend.cpu.lanes

rows of binary32 and binary64 elements at any strides, several outputs at a time where a row is contiguous

every output is computed by the operations of the scalar reference path in its order and precision, widening
binary32 operands and rounding once on store, so results are bitwise identical to that path. binary32 rows
stay in binary32 where that is exact: a single rounding of one sum, difference, product, quotient or square
root of binary32 operands equals the reference's binary64 result rounded once, and comparisons and selections
round nothing. sums and maxima keep each output's contraction order, so only neighbouring outputs share a step

Source: [`src/backend/cpu/lanes.mach`](../../../../src/backend/cpu/lanes.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here: any elementwise operation, sum or maximum whose operands and output share one real precision |
| [`evaluate`](#evaluate) | evaluate a command this module covers |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether a command is evaluated here: any elementwise operation, sum or maximum whose operands and output
share one real precision

| Parameter | |
| :--- | :--- |
| `c` | validated command |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command)
```

evaluate a command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated command for which covers holds |

