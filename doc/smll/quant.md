[smll](README.md) / **quant**

# smll.quant

symmetric weight-only quantization for inference on a separate or shared device

Source: [`src/quant.mach`](../../src/quant.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Format`](#format) | `tag` | number of bits per weight code |
| [`Matrix`](#matrix) | `rec` | packed output rows with one binary32 scale per group of 32 input features |

| Functions | |
| :--- | :--- |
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
}
```

number of bits per weight code

| Case | Payload | |
| :--- | :--- | :--- |
| `int8` |  | symmetric values from -127 to 127 |
| `int4` |  | symmetric values from -7 to 7 |

### Matrix

```mach
pub rec Matrix {
    format:  Format;
    inputs:  usize;
    outputs: usize;
    words:   *Tensor;
}
```

packed output rows with one binary32 scale per group of 32 input features

| Field | Type | |
| :--- | :--- | :--- |
| `format` | `Format` | code layout |
| `inputs` | `usize` | logical input width before padding |
| `outputs` | `usize` | number of rows |
| `words` | `*Tensor` | dense int32 tensor of raw scale and code words, owned by the packing tape |

## Functions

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
| `x` | real tensor shaped [..., inputs] |
| `m` | packed weight matrix |
| `bias` | optional output bias on t |
| **returns** | real tensor shaped [..., outputs] or nil on failure |

