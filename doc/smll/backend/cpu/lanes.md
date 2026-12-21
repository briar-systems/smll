[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **lanes**

# smll.backend.cpu.lanes

contiguous rows of binary32 and binary64 elements, several outputs at a time

each lane performs the operations of the scalar reference path in its order and precision, widening binary32
operands and rounding once on store, so results are bitwise identical to that path. binary32 rows that need
no blending stay in binary32 lanes where that is exact: a single rounding of one sum, difference, product
or quotient of binary32 operands equals the reference's binary64 result rounded once, and comparisons
and selections round nothing

Source: [`src/backend/cpu/lanes.mach`](../../../../src/backend/cpu/lanes.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether every row of a command is a contiguous run in one real precision this module evaluates |
| [`evaluate`](#evaluate) | evaluate a command this module covers |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command) u1
```

whether every row of a command is a contiguous run in one real precision this module evaluates

| Parameter | |
| :--- | :--- |
| `c` | validated command |
| **returns** | one for fills, copies, rectifiers, arithmetic, sums and maxima over contiguous binary32 or binary64 rows |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command)
```

evaluate a command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated command for which covers holds |

