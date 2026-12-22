[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **lanes**

# smll.backend.cpu.lanes

rows of real elements at any strides, several outputs at a time where a row is contiguous

every output is computed by the operations of the scalar reference path in its order and precision, widening
binary32 operands and rounding once on store, so results are bitwise identical to that path. binary32 rows
stay in binary32 where that is exact: a single rounding of one sum, difference, product, quotient or square
root of binary32 operands equals the reference's binary64 result rounded once, and comparisons and selections
round nothing. sums and maxima keep each output's contraction order, so only neighbouring outputs share a step

16-bit rows widen to binary32 and round their results back wherever that is exact too. the reference itself rounds a
bfloat through binary32, so any binary32 row that equals it does once rounded. a binary16 holds 11 significant bits,
and one sum, difference, product, quotient or square root of such operands rounded to at least 2 * 11 + 2 bits, as
binary32 has, never lands on a halfway point it was not on, so rounding it again gives the nearest binary16. subnormal
results are no exception: sums and products there are exact in binary32, and a quotient lies further from every halfway
point than binary32 rounds. any other scale or blend of halves is computed in binary64 and rounded once

Source: [`src/backend/cpu/lanes.mach`](../../../../src/backend/cpu/lanes.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here: any elementwise operation, sum or maximum whose operands and output share one real precision, copies of 16-bit elements into binary32, and plain copies of binary32 into 16 bits |
| [`evaluate`](#evaluate) | evaluate a command this module covers |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether a command is evaluated here: any elementwise operation, sum or maximum whose operands and output
share one real precision, copies of 16-bit elements into binary32, and plain copies of binary32 into 16 bits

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

