[smll](README.md) / **quant**

# smll.quant

symmetric weight-only quantization for inference on a separate or shared device

Source: [`src/quant.mach`](../../src/quant.mach)

Uses types from [`smll.backend`](backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Format`](#format) | `tag` | number of bits per weight code |
| [`Matrix`](#matrix) | `rec` | packed output rows in groups of 32 input features; int8 and int4 store a binary32 scale in word 0, while int4_min stores bfloat16 scale (low half) and min (high half) in word 0 |

| Functions | |
| :--- | :--- |
| [`contraction`](#contraction) | backend contraction tag matching format |
| [`supports`](#supports) | whether a device multiplies by a packed format in at least one real precision |
| [`blank`](#blank) | allocate an uninitialized packed matrix owned by t |
| [`write`](#write) | copy packed rows from host words into m starting at row first |
| [`pack`](#pack) | pack a dense matrix a bounded stretch at a time |
| [`bytes`](#bytes) | device storage a matrix takes |
| [`linear`](#linear) | project the last axis through packed rows without materializing floating point weights |

---

## Types

### Format

```mach
pub tag Format: u8 {
    int8;
    int4;
    int4_min;
}
```

number of bits per weight code

| Case | Payload | |
| :--- | :--- | :--- |
| `int8` |  | quant.pack writes -127 to 127 under positive scales; backends also decode negative scales and code 255 (+128) |
| `int4` |  | quant.pack writes -7 to 7 under positive scales; backends also decode negative scales and code 15 (+8) |
| `int4_min` |  | 5 u32 words (20 bytes / 32 weights). word 0 holds bfloat16 RNE scale in low 16 bits and bfloat16 RNE min in high 16 bits; words 1..4 hold unsigned 4-bit codes 0..15 in int4 plane order (scale * code + min). quant.pack starts from the bfloat16-rounded range header and tries error-minimizing least-squares refits from tighter lo- and hi-anchored scales, keeping whichever rounded header yields the lowest squared error. equal-weight blocks store scale = 1.0, codes 0, and min = bfloat(w). trailing padded codes of a partial last block mean nothing (no kernel may read them; activations beyond inner must be zeroed or omitted). rejects non-finite weights, non-finite hi - lo span, and values overflowing bfloat16 |

### Matrix

```mach
pub rec Matrix {
    format:  Format;
    inputs:  usize;
    outputs: usize;
    words:   *Tensor;
}
```

packed output rows in groups of 32 input features; int8 and int4 store a binary32 scale in word 0, while int4_min
stores bfloat16 scale (low half) and min (high half) in word 0

| Field | Type | |
| :--- | :--- | :--- |
| `format` | `Format` | code layout |
| `inputs` | `usize` | logical input width before padding |
| `outputs` | `usize` | number of rows |
| `words` | `*Tensor` | dense int32 tensor of raw header and code words, owned by the packing tape |

## Functions

### contraction

```mach
pub fun contraction(format: Format) smll.backend.Contraction
```

backend contraction tag matching format

| Parameter | |
| :--- | :--- |
| `format` | packed code layout |
| **returns** | matching backend contraction tag |

### supports

```mach
pub fun supports(d: *smll.backend.Device, format: Format) u1
```

whether a device multiplies by a packed format in at least one real precision

| Parameter | |
| :--- | :--- |
| `d` | live device |
| `format` | packed code layout |
| **returns** | one when d accepts the format via backend.supports, zero otherwise |

### blank

```mach
pub fun blank(t: *Tape, outputs: usize, inputs: usize, format: Format) *Matrix
```

allocate an uninitialized packed matrix owned by t

| Parameter | |
| :--- | :--- |
| `t` | destination tape on the device that will multiply by the matrix |
| `outputs` | number of rows (must be nonzero) |
| `inputs` | logical input width before padding (must be nonzero) |
| `format` | packed code width |
| **returns** | matrix owned by t, or nil with the error on t |

### write

```mach
pub fun write(m: *Matrix, first: usize, rows: usize, words: *u32) u1
```

copy packed rows from host words into m starting at row first

| Parameter | |
| :--- | :--- |
| `m` | packed matrix destination |
| `first` | starting row index |
| `rows` | number of rows to write |
| `words` | host buffer holding rows of packed u32 scale and code words |
| **returns** | one on success, zero on invalid matrix, bounds, or transfer failure |

### pack

```mach
pub fun pack(t: *Tape, weight: *Tensor, format: Format) *Matrix
```

pack a dense matrix a bounded stretch at a time. the result is independent of the weights, which may then be released

| Parameter | |
| :--- | :--- |
| `t` | destination tape, on the device that will multiply by the matrix. it must outlive every use of the matrix |
| `weight` | dense real tensor shaped [outputs, inputs], possibly on another device |
| `format` | packed code width |
| **returns** | matrix owned by t, or nil with the error on t, a domain error for a weight that is not finite |

### bytes

```mach
pub fun bytes(m: *Matrix) usize
```

device storage a matrix takes

| Parameter | |
| :--- | :--- |
| `m` | packed matrix |
| **returns** | bytes of scales, codes and padding |

### linear

```mach
pub fun linear(t: *Tape, x: *Tensor, m: *Matrix, bias: *Tensor) *Tensor
```

project the last axis through packed rows without materializing floating point weights

| Parameter | |
| :--- | :--- |
| `t` | inference tape on the packed matrix device |
| `x` | real tensor shaped [..., inputs], cast to t's autocast precision when set |
| `m` | packed weight matrix |
| `bias` | optional output bias on t |
| **returns** | real tensor shaped [..., outputs] in t's product precision, or nil on failure |

