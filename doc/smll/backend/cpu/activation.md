[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **activation**

# smll.backend.cpu.activation

the exponential, activations and their gradients in vector lanes over any strides

a row is computed in binary32, or in binary64 for a binary64 output. every element passes through the same lanes, those
after the last whole vector too, so neither the split over threads nor the processor shows in a result. the scalar
reference computes in binary64, so binary32 differs from it by a few units in the last place

an exponential turns the rounding error of its argument into a relative error of its result. the arguments that
grow faster than x are therefore kept in two parts, and tails stay as accurate as the rest of a curve

Source: [`src/backend/cpu/activation.mach`](../../../../src/backend/cpu/activation.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here, which takes operands no wider than the precision it is computed in |
| [`evaluate`](#evaluate) | evaluate every output of a command |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command, op: smll.backend.Pointwise) u1
```

whether a command is evaluated here, which takes operands no wider than the precision it is computed in

| Parameter | |
| :--- | :--- |
| `c` | validated pointwise command |
| `op` | pointwise operation from c.kind.pointwise |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, op: smll.backend.Pointwise)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `op` | pointwise operation from c.kind.pointwise |

