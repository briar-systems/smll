[smll](README.md) / **kernel**

# smll.kernel

maps tensor layouts onto backend commands. one iteration space per call, coalesced and split into rank-four commands

Source: [`src/kernel.mach`](../../src/kernel.mach)

Uses types from [`smll.backend`](backend.md).

| Functions | |
| :--- | :--- |
| [`fill`](#fill) | write alpha into every element of a view |
| [`pointwise`](#pointwise) | y = alpha * op(a, b) + beta * y with right-aligned broadcasting of a and b to y |
| [`reduce`](#reduce) | reduce the axes where x is longer than y |
| [`contract`](#contract) | batched matrix product y = alpha * a b + beta * y over broadcast leading axes |
| [`gather`](#gather) | copy rows of a matrix selected by an int32 index vector |
| [`scatter`](#scatter) | add rows of a source matrix into distinct destination rows following a segment plan |

---

## Functions

### fill

```mach
pub fun fill(y: *Tensor, value: f64) u1
```

write alpha into every element of a view

| Parameter | |
| :--- | :--- |
| `y` | destination view |
| `value` | value to store |
| **returns** | one on submission |

### pointwise

```mach
pub fun pointwise(op: smll.backend.Operation, y: *Tensor, a: *Tensor, b: *Tensor, alpha: f64, beta: f64,
    unary: fun(f64) f64, binary: fun(f64, f64) f64) u1
```

y = alpha * op(a, b) + beta * y with right-aligned broadcasting of a and b to y

| Parameter | |
| :--- | :--- |
| `op` | elementwise operation |
| `y` | destination view |
| `a` | first operand |
| `b` | second operand, nil for unary operations |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| `unary` | scalar map for unary host callbacks, otherwise nil |
| `binary` | scalar zip for binary host callbacks, otherwise nil |
| **returns** | one on submission, zero on incompatible shapes or unsupported work |

### reduce

```mach
pub fun reduce(op: smll.backend.Operation, y: *Tensor, x: *Tensor, alpha: f64, beta: f64) u1
```

reduce the axes where x is longer than y. y is right-aligned to x with extent one on reduced axes

| Parameter | |
| :--- | :--- |
| `op` | sum or maximum |
| `y` | destination view |
| `x` | input, reducing along at most one axis after merging contiguous reduced axes |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero when the reduced axes cannot merge |

### contract

```mach
pub fun contract(y: *Tensor, a: *Tensor, b: *Tensor, alpha: f64, beta: f64) u1
```

batched matrix product y = alpha * a b + beta * y over broadcast leading axes

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped [..., m, n] |
| `a` | left operand shaped [..., m, k] |
| `b` | right operand shaped [..., k, n] |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes |

### gather

```mach
pub fun gather(y: *Tensor, table: *Tensor, rows: *Tensor, alpha: f64, beta: f64) u1
```

copy rows of a matrix selected by an int32 index vector

| Parameter | |
| :--- | :--- |
| `y` | destination view shaped [n, width] |
| `table` | source matrix shaped [rows, width] |
| `rows` | int32 vector of n row numbers below the table's row count |
| `alpha` | result scale |
| `beta` | previous output scale, zero to overwrite |
| **returns** | one on submission, zero on incompatible shapes |

### scatter

```mach
pub fun scatter(y: *Tensor, source: *Tensor, plan: *Tensor, segments: usize, alpha: f64, beta: f64) u1
```

add rows of a source matrix into distinct destination rows following a segment plan

| Parameter | |
| :--- | :--- |
| `y` | destination matrix shaped [rows, width], row stride taken from its layout |
| `source` | matrix shaped [n, width] |
| `plan` | dense int32 plan of segments destinations, segments + 1 starts and n source rows |
| `segments` | number of distinct destination rows |
| `alpha` | result scale |
| `beta` | previous output scale |
| **returns** | one on submission, zero on incompatible shapes |

