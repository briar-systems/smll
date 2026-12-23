[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **packed**

# smll.backend.cpu.packed

packing weights, and products of dense activation rows with packed ones, decoding each block where it is used

a block is decoded once for up to four activation rows. every output sums its blocks in order in the same lanes
whatever rows share the decoding, so the result does not depend on how a caller splits the output

Source: [`src/backend/cpu/packed.mach`](../../../../src/backend/cpu/packed.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether evaluate computes a command |
| [`evaluate`](#evaluate) | compute a covered command in vector lanes |
| [`dot`](#dot) | one output of any precision, decoding a weight at a time and summing in binary64 |
| [`widen`](#widen) | widen one block of stored weights to binary32, the rest zeros |
| [`encode`](#encode) | pack whole blocks of weights |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command, op: smll.backend.Contraction) u1
```

whether evaluate computes a command

| Parameter | |
| :--- | :--- |
| `c` | validated contraction command |
| `op` | contraction kind from c.kind.contract |
| **returns** | one for a packed product of binary32 activations into a binary32 output, rows along the third axis |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, four: u1)
```

compute a covered command in vector lanes

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `four` | one for q4, zero for q8 |

### dot

```mach
pub fun dot(c: *smll.backend.Command, four: u1, a: usize, b: usize) f64
```

one output of any precision, decoding a weight at a time and summing in binary64

| Parameter | |
| :--- | :--- |
| `c` | validated q4 or q8 command |
| `four` | one for q4, zero for q8 |
| `a` | first activation |
| `b` | first scale word |
| **returns** | unblended output |

### widen

```mach
pub fun widen(dtype: smll.backend.DType, raw: ptr, start: usize, count: usize, out: *f32)
```

widen one block of stored weights to binary32, the rest zeros. weights beyond binary32 become infinite

| Parameter | |
| :--- | :--- |
| `dtype` | real precision of the weights |
| `raw` | stored weights |
| `start` | first of them |
| `count` | weights in the block, at most a whole one |
| `out` | receives a whole block |

### encode

```mach
pub fun encode(four: u1, x: *f32, count: usize, out: *u32) u1
```

pack whole blocks of weights

| Parameter | |
| :--- | :--- |
| `four` | one for four-bit codes, zero for eight |
| `x` | count blocks of weights, back to back |
| `count` | number of blocks |
| `out` | receives their scales and codes |
| **returns** | one on success, zero if a weight is not finite |

