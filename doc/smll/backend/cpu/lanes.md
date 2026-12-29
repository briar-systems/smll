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
| [`covers_pointwise`](#covers_pointwise) | whether a pointwise command is evaluated here: operands and output sharing one real precision, copies of 16-bit elements into binary32, and plain copies of binary32 into 16 bits |
| [`covers_adaptive`](#covers_adaptive) | whether an adaptive command is evaluated here |
| [`covers_unary`](#covers_unary) | whether a unary callback command is evaluated here |
| [`covers_binary`](#covers_binary) | whether a binary callback command is evaluated here |
| [`covers_reduce`](#covers_reduce) | whether a reduction command is evaluated here |
| [`host_values`](#host_values) | decode a contiguous row as backend.load does |
| [`evaluate_pointwise`](#evaluate_pointwise) | evaluate a pointwise command this module covers |
| [`evaluate_adaptive`](#evaluate_adaptive) | evaluate an adaptive command this module covers |
| [`evaluate_unary`](#evaluate_unary) | evaluate a unary callback command this module covers |
| [`evaluate_binary`](#evaluate_binary) | evaluate a binary callback command this module covers |
| [`evaluate_reduce`](#evaluate_reduce) | evaluate a reduction command this module covers |
| [`covers_scatter`](#covers_scatter) | whether a segmented scatter is evaluated here |
| [`evaluate_scatter`](#evaluate_scatter) | evaluate some segments of a scatter covers_scatter accepts |

---

## Functions

### covers_pointwise

```mach
pub fun covers_pointwise(c: *smll.backend.Command, op: smll.backend.Pointwise) u1
```

whether a pointwise command is evaluated here: operands and output sharing one real precision, copies of 16-bit elements
into binary32, and plain copies of binary32 into 16 bits

| Parameter | |
| :--- | :--- |
| `c` | validated pointwise command |
| `op` | pointwise operation from c.kind.pointwise |
| **returns** | one when evaluate_pointwise accepts the command |

### covers_adaptive

```mach
pub fun covers_adaptive(c: *smll.backend.Command) u1
```

whether an adaptive command is evaluated here

| Parameter | |
| :--- | :--- |
| `c` | validated adaptive command |
| **returns** | one when all operands and output share one real precision |

### covers_unary

```mach
pub fun covers_unary(c: *smll.backend.Command) u1
```

whether a unary callback command is evaluated here

| Parameter | |
| :--- | :--- |
| `c` | validated unary command |
| **returns** | one when input and output share one real precision |

### covers_binary

```mach
pub fun covers_binary(c: *smll.backend.Command) u1
```

whether a binary callback command is evaluated here

| Parameter | |
| :--- | :--- |
| `c` | validated binary command |
| **returns** | one when both inputs and output share one real precision |

### covers_reduce

```mach
pub fun covers_reduce(c: *smll.backend.Command) u1
```

whether a reduction command is evaluated here

| Parameter | |
| :--- | :--- |
| `c` | validated reduce command |
| **returns** | one when input and output share one real precision |

### host_values

```mach
pub fun host_values(dtype: smll.backend.DType, from: ptr, n: usize, out: *f64)
```

decode a contiguous row as backend.load does

| Parameter | |
| :--- | :--- |
| `dtype` | representation of the row |
| `from` | first element |
| `n` | number of elements |
| `out` | receives n host values |

### evaluate_pointwise

```mach
pub fun evaluate_pointwise(c: *smll.backend.Command, op: smll.backend.Pointwise)
```

evaluate a pointwise command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated pointwise command for which covers_pointwise holds |
| `op` | pointwise operation from c.kind.pointwise |

### evaluate_adaptive

```mach
pub fun evaluate_adaptive(c: *smll.backend.Command, epsilon: f64)
```

evaluate an adaptive command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated adaptive command for which covers_adaptive holds |
| `epsilon` | stabilizer added outside the square root from c.kind.adaptive.epsilon |

### evaluate_unary

```mach
pub fun evaluate_unary(c: *smll.backend.Command, f: fun(f64) f64)
```

evaluate a unary callback command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated unary command for which covers_unary holds |
| `f` | host callback from c.kind.unary |

### evaluate_binary

```mach
pub fun evaluate_binary(c: *smll.backend.Command, f: fun(f64, f64) f64)
```

evaluate a binary callback command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated binary command for which covers_binary holds |
| `f` | host callback from c.kind.binary |

### evaluate_reduce

```mach
pub fun evaluate_reduce(c: *smll.backend.Command, op: smll.backend.Reduction)
```

evaluate a reduction command this module covers

| Parameter | |
| :--- | :--- |
| `c` | validated reduce command for which covers_reduce holds |
| `op` | reduction kind from c.kind.reduce |

### covers_scatter

```mach
pub fun covers_scatter(c: *smll.backend.Command) u1
```

whether a segmented scatter is evaluated here

| Parameter | |
| :--- | :--- |
| `c` | validated scatter command |
| **returns** | one when the source and the output share one real precision and their rows are contiguous |

### evaluate_scatter

```mach
pub fun evaluate_scatter(c: *smll.backend.Command, from: usize, to: usize)
```

evaluate some segments of a scatter covers_scatter accepts

| Parameter | |
| :--- | :--- |
| `c` | command |
| `from` | first segment |
| `to` | segment after the last |

