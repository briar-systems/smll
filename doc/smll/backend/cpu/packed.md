[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **packed**

# smll.backend.cpu.packed

packing weights, and products of dense activation rows with packed ones, decoding each block where it is used

a block is decoded once for up to four activation rows. every output sums its blocks in order in the same lanes
whatever rows share the decoding, so the result does not depend on how a caller splits the output

Source: [`src/backend/cpu/packed.mach`](../../../../src/backend/cpu/packed.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`pack_min_header`](#pack_min_header) | pack a bfloat16 scale (low half) and min (high half) into one block header word |
| [`pad_repeat`](#pad_repeat) | fill the trailing slots of a partial block by repeating its live weights in turn so padding preserves the block range without weighting any single entry higher |
| [`covers`](#covers) | whether evaluate computes a command |
| [`evaluate`](#evaluate) | compute a covered command in vector lanes |
| [`dot`](#dot) | one output of any precision, decoding a weight at a time and summing in binary64 |
| [`widen`](#widen) | widen one block of stored weights to binary32, the rest zeros |
| [`encode`](#encode) | pack whole blocks of weights |

---

## Functions

### pack_min_header

```mach
pub fun pack_min_header(scale: f32, min: f32, out: *u32) u1
```

pack a bfloat16 scale (low half) and min (high half) into one block header word

| Parameter | |
| :--- | :--- |
| `scale` | block scale; zero is preserved rather than replaced with one |
| `min` | block offset |
| `out` | receives the packed header word |
| **returns** | one on success, zero if out is nil or either operand is non-finite or overflows bfloat16 |

### pad_repeat

```mach
pub fun pad_repeat(values: *f32, count: usize)
```

fill the trailing slots of a partial block by repeating its live weights in turn
so padding preserves the block range without weighting any single entry higher

| Parameter | |
| :--- | :--- |
| `values` | block of GROUP binary32 weights with count live entries |
| `count` | number of live weights in values |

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
pub fun evaluate(c: *smll.backend.Command, op: smll.backend.Contraction)
```

compute a covered command in vector lanes

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `op` | contraction format (q4, q4_min or q8) |

### dot

```mach
pub fun dot(c: *smll.backend.Command, op: smll.backend.Contraction, a: usize, b: usize) f64
```

one output of any precision, decoding a weight at a time and summing in binary64

| Parameter | |
| :--- | :--- |
| `c` | validated q4, q4_min or q8 command |
| `op` | contraction format (q4, q4_min or q8) |
| `a` | first activation |
| `b` | first header word |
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
pub fun encode(op: smll.backend.Contraction, x: *f32, count: usize, out: *u32) u1
```

pack whole blocks of weights

| Parameter | |
| :--- | :--- |
| `op` | contraction format (q4, q4_min or q8); product returns zero |
| `x` | count blocks of weights, back to back |
| `count` | number of blocks |
| `out` | receives their headers and codes |
| **returns** | one on success, zero if op is product or a weight cannot be encoded finitely |

