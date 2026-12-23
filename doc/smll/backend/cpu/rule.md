[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **rule**

# smll.backend.cpu.rule

scalar rules of the elementwise operations in binary64, the one definition the reference path and the typed rows share

Source: [`src/backend/cpu/rule.mach`](../../../../src/backend/cpu/rule.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`paired_pointwise`](#paired_pointwise) | whether a pointwise operation reads its second operand |
| [`value_pointwise`](#value_pointwise) | the value of a pointwise operation before it is scaled and stored |

---

## Functions

### paired_pointwise

```mach
pub fun paired_pointwise(op: smll.backend.Pointwise) u1
```

whether a pointwise operation reads its second operand

| Parameter | |
| :--- | :--- |
| `op` | pointwise operation |
| **returns** | one for arithmetic and activation gradients |

### value_pointwise

```mach
pub fun value_pointwise(op: smll.backend.Pointwise, narrow: u1, x: f64, y: f64) f64
```

the value of a pointwise operation before it is scaled and stored

| Parameter | |
| :--- | :--- |
| `op` | pointwise operation |
| `narrow` | one when the output buffer is narrower than binary64 (selects the 5-term erf approximation) |
| `x` | first operand, unused by fill |
| `y` | second operand, used by paired operations only |
| **returns** | the result in binary64 |

