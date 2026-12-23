[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **softmax**

# smll.backend.cpu.softmax

rows of probabilities, their gradient and the sparse cross-entropy built on them, in vector lanes

a row belongs to one thread, and is computed in binary32, or in binary64 for a binary64 output. exponentials add up in
a fixed number of lanes over a span and the spans add up in binary64, so neither the split over threads nor the
processor shows in a result

Source: [`src/backend/cpu/softmax.mach`](../../../../src/backend/cpu/softmax.mach)

Uses types from [`smll.backend`](../../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Mode`](#mode) | `tag` | mode of a softmax or sparse cross-entropy command |

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command is evaluated here, which takes operands no wider than the precision it is computed in and rows that fill a vector, since the scalar reference is faster over shorter ones |
| [`evaluate`](#evaluate) | evaluate every output of a command |

---

## Types

### Mode

```mach
pub tag Mode: u8 {
    scores;
    gradient;
    entropy;
    entropy_grad;
}
```

mode of a softmax or sparse cross-entropy command

| Case | Payload | |
| :--- | :--- | :--- |
| `scores` |  | scaled/biased softmax probabilities over visible prefix |
| `gradient` |  | softmax gradient from probabilities and incoming gradient |
| `entropy` |  | sparse cross-entropy loss scalar per row |
| `entropy_grad` |  | sparse cross-entropy gradient per row |

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command, labeled: u1) u1
```

whether a command is evaluated here, which takes operands no wider than the precision it is computed in and rows that
fill a vector, since the scalar reference is faster over shorter ones

| Parameter | |
| :--- | :--- |
| `c` | validated softmax, softmax_grad or entropy command |
| `labeled` | one for entropy loss or gradient, zero for softmax or softmax_grad |
| **returns** | one when evaluate accepts the command |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, mode: Mode, scale: f64, visible: usize)
```

evaluate every output of a command

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `mode` | scores, gradient, entropy or entropy_grad |
| `scale` | score multiplier for Mode.scores, ignored otherwise |
| `visible` | visible prefix of row 0 for Mode.scores, ignored otherwise |

