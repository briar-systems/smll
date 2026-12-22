[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **narrow**

# smll.backend.cpu.narrow

16-bit storage behind kernels that compute in binary32

packing copies the bits of an operand into the end of the space its panel takes, then widens the panel in place, so
no more of the operand is ever held in binary32 than one panel. a contraction into 16-bit outputs sums in a hold of
binary32 elements, which starts from the previous outputs and is rounded into them once, after the last contraction
block

every element of a row is converted by the same operations wherever it lies, so results do not depend on how a caller
splits a row

Source: [`src/backend/cpu/narrow.mach`](../../../../src/backend/cpu/narrow.mach)

Uses types from [`smll.backend`](../../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Half`](#half) | `rec` | an element of half in the kernels of a processor for which vector.converts holds, where f16 names the same storage converted by integer operations |

| Functions | |
| :--- | :--- |
| [`stored`](#stored) | whether storage is one of the 16-bit formats |
| [`fits_single`](#fits_single) | whether binary32 kernels compute with storage |
| [`lanes`](#lanes) | neighbouring elements of any storage as lanes of the precision they are computed in |
| [`element`](#element) | one element as lanes widens it |
| [`put`](#put) | round one value into storage as the reference does |
| [`read_row`](#read_row) | read as read does, inside a kernel that has chosen its vector unit |
| [`write_row`](#write_row) | write as write does, inside a kernel that has chosen its vector unit |
| [`read`](#read) | read a row of 16-bit storage |
| [`write`](#write) | round a row into 16-bit storage, to nearest with ties to even |
| [`bits`](#bits) | where the bits of n elements go before widen makes a panel of them, which is the panel itself for storage of its own precision |
| [`widen`](#widen) | turn the bits of a panel into its elements in place |

---

## Types

### Half

```mach
pub rec Half {
    value: f16;
}
```

an element of half in the kernels of a processor for which vector.converts holds, where f16 names the same storage
converted by integer operations. both give the same bits, except that a signalling nan widens to a quiet one here, as
the scalar conversion has it

| Field | Type | |
| :--- | :--- | :--- |
| `value` | `f16` | the element |

## Functions

### stored

```mach
pub fun stored(dtype: smll.backend.DType) u1
```

whether storage is one of the 16-bit formats

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| **returns** | one for half and bfloat |

### fits_single

```mach
pub fun fits_single(dtype: smll.backend.DType) u1
```

whether binary32 kernels compute with storage

| Parameter | |
| :--- | :--- |
| `dtype` | element representation |
| **returns** | one for single, half and bfloat |

### lanes

```mach
#[inline("always")]
pub fun lanes[S, V](from: *S) V
```

neighbouring elements of any storage as lanes of the precision they are computed in

| Parameter | |
| :--- | :--- |
| `[S]` | f16 or Half for half, u16 for bfloat, or the lanes' own type |
| `[V]` | vector of eight or four binary32 lanes, or any vector of S |
| `from` | first element |
| **returns** | one element to a lane |

### element

```mach
#[inline("always")]
pub fun element[S, T](from: *S) T
```

one element as lanes widens it

| Parameter | |
| :--- | :--- |
| `[S]` | f16 or Half for half, u16 for bfloat, or T |
| `[T]` | precision it is computed in |
| `from` | the element |
| **returns** | its value |

### put

```mach
#[inline("always")]
pub fun put[S](to: *S, value: f64)
```

round one value into storage as the reference does

| Parameter | |
| :--- | :--- |
| `[S]` | f16 for half, u16 for bfloat, or a real type |
| `to` | the element |
| `value` | value to round |

### read_row

```mach
#[inline("always")]
pub fun read_row[S](from: *S, by: usize, n: usize, to: *f32)
```

read as read does, inside a kernel that has chosen its vector unit

| Parameter | |
| :--- | :--- |
| `[S]` | f16 or Half for half, or u16 for bfloat |
| `from` | first element |
| `by` | elements between neighbours |
| `n` | element count |
| `to` | binary32 elements |

### write_row

```mach
#[inline("always")]
pub fun write_row[S](from: *f32, n: usize, to: *S, by: usize)
```

write as write does, inside a kernel that has chosen its vector unit

| Parameter | |
| :--- | :--- |
| `[S]` | f16 or Half for half, or u16 for bfloat |
| `from` | binary32 elements |
| `n` | element count |
| `to` | first element |
| `by` | elements between neighbours |

### read

```mach
pub fun read(dtype: smll.backend.DType, from: ptr, by: usize, n: usize, to: *f32)
```

read a row of 16-bit storage

| Parameter | |
| :--- | :--- |
| `dtype` | half or bfloat |
| `from` | first element |
| `by` | elements between neighbours |
| `n` | element count |
| `to` | binary32 elements, which may end where the row does |

### write

```mach
pub fun write(dtype: smll.backend.DType, from: *f32, n: usize, to: ptr, by: usize)
```

round a row into 16-bit storage, to nearest with ties to even

| Parameter | |
| :--- | :--- |
| `dtype` | half or bfloat |
| `from` | binary32 elements apart from the row |
| `n` | element count |
| `to` | first element |
| `by` | elements between neighbours |

### bits

```mach
pub fun bits[T](dtype: smll.backend.DType, panel: *T, n: usize) ptr
```

where the bits of n elements go before widen makes a panel of them, which is the panel itself for storage of its own
precision

| Parameter | |
| :--- | :--- |
| `[T]` | precision of the panel |
| `dtype` | representation of the bits, no wider than T |
| `panel` | space for n elements of T |
| `n` | element count |
| **returns** | first of the bits, which end where the panel does |

### widen

```mach
pub fun widen[T](dtype: smll.backend.DType, panel: *T, n: usize)
```

turn the bits of a panel into its elements in place

| Parameter | |
| :--- | :--- |
| `[T]` | precision of the panel |
| `dtype` | representation of the bits, no wider than T |
| `panel` | panel whose bits lie where bits says |
| `n` | element count |

