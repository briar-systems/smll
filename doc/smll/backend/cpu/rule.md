[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **rule**

# smll.backend.cpu.rule

scalar rules of the elementwise operations in binary64, the one definition the reference path and the typed rows share

Source: [`src/backend/cpu/rule.mach`](../../../../src/backend/cpu/rule.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`elementwise`](#elementwise) | whether an operation writes one output per coordinate from one element of each operand there |
| [`paired`](#paired) | whether an elementwise operation reads its second operand |
| [`value`](#value) | the value of an elementwise operation before it is scaled and stored |

---

## Functions

### elementwise

```mach
pub fun elementwise(op: smll.backend.Operation) u1
```

whether an operation writes one output per coordinate from one element of each operand there

| Parameter | |
| :--- | :--- |
| `op` | requested operation |
| **returns** | zero for products, convolutions, pooling, reductions, indexed operations, affine and adam |

### paired

```mach
pub fun paired(op: smll.backend.Operation) u1
```

whether an elementwise operation reads its second operand

| Parameter | |
| :--- | :--- |
| `op` | elementwise operation |
| **returns** | one for arithmetic, activation gradients and caller-provided zips |

### value

```mach
pub fun value(c: *smll.backend.Command, x: f64, y: f64) f64
```

the value of an elementwise operation before it is scaled and stored

| Parameter | |
| :--- | :--- |
| `c` | command naming the operation and any caller-provided rule |
| `x` | first operand, unused by fill |
| `y` | second operand, used by paired operations only |
| **returns** | the result in binary64 |

