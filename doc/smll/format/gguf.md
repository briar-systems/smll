[smll](../README.md) / [format](README.md) / **gguf**

# smll.format.gguf

fail-closed GGUF v3 reader with positioned tensor reads and strict validation caps

Source: [`src/format/gguf.mach`](../../../src/format/gguf.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.format.payload`](payload.md), [`smll.quant`](../quant.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Error`](#error) | `tag` | reason a GGUF file, metadata query, or tensor read failed |
| [`SourceKind`](#sourcekind) | `tag` | backing storage kind for an opened GGUF file |
| [`Str`](#str) | `rec` | borrowed UTF-8 byte slice with explicit length (may contain embedded NUL in values) |
| [`ArrayInfo`](#arrayinfo) | `rec` | location and shape of a top-level metadata array payload inside the header |
| [`Kv`](#kv) | `rec` | parsed metadata key-value entry |
| [`TensorInfo`](#tensorinfo) | `rec` | validated metadata describing one tensor in the data section |
| [`File`](#file) | `rec` | open, validated GGUF v3 file handle |

| Functions | |
| :--- | :--- |
| [`dtype_name`](#dtype_name) | human-readable name for a GGML tensor type code, or "unknown" |
| [`open`](#open) | open and validate a GGUF v3 file up to FILE_MAX bytes |
| [`open_bytes`](#open_bytes) | open and validate an in-memory GGUF v3 archive up to FILE_MAX bytes |
| [`dnit`](#dnit) | release resources held by f and reset it to empty (idempotent) |
| [`str_equals`](#str_equals) | compare a length-delimited Str with a NUL-terminated literal byte for byte |
| [`kv_find`](#kv_find) | look up a metadata KV entry by exact key name |
| [`kv_u32`](#kv_u32) | read a UINT32 metadata value |
| [`kv_f32`](#kv_f32) | read a FLOAT32 metadata value |
| [`kv_str`](#kv_str) | read a STRING metadata value |
| [`kv_bool`](#kv_bool) | read a BOOL metadata value |
| [`kv_array_info`](#kv_array_info) | read shape and header payload bounds for an ARRAY metadata value |
| [`each_string`](#each_string) | visit each element of a STRING metadata array in order without retaining the array in memory |
| [`read_array_i32`](#read_array_i32) | read an INT32 metadata array into caller-provided buffer of exact length count |
| [`read_array_f32`](#read_array_f32) | read a FLOAT32 metadata array into caller-provided buffer of exact length count |
| [`tensor_find`](#tensor_find) | look up a tensor descriptor by exact name |
| [`packed_format`](#packed_format) | packed format suited to a GGUF tensor type without extra rounding where possible: Q4_0 (int4) and Q8_0 (int8) are lossless exact transcodes; Q4_1 and Q4_K (int4_min) transcode directly keeping original 4-bit codes while rounding (scale, min) to bfloat16 RNE (refusing non-finite rounded values); Q5_0, Q5_1, Q5_K, Q6_K, and floating-point types use int8 |
| [`validate_tensor_as`](#validate_tensor_as) | validate tensor shape, dtype support (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K), finiteness, and destination representability without a destination tensor |
| [`validate_tensor`](#validate_tensor) | validate tensor shape, density, dtype support (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K), finiteness, and destination representability pre-write |
| [`transfer_tensor`](#transfer_tensor) | stream tensor data into x after validate_tensor |
| [`transfer_tensor_rope_unpermute`](#transfer_tensor_rope_unpermute) | stream the rows of a matrix, or the values of a vector, into x with GGUF-interleaved -> HF split-half RoPE row unpermutation after validate_tensor |
| [`pack_tensor`](#pack_tensor) | stream a 2D GGUF tensor directly into an allocated quant.Matrix, unpermuting interleaved RoPE rows when head_dim > 0 |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `FILE_MAX` | `u64` | `1 << 40` | hard validation caps |
| `HEADER_MAX` | `u64` | `128 << 20` |  |
| `KV_MAX` | `usize` | `65536` |  |
| `TENSOR_MAX` | `usize` | `65536` |  |
| `KEY_MAX` | `usize` | `65535` |  |
| `TENSOR_NAME_MAX` | `usize` | `256` |  |
| `STRING_MAX` | `usize` | `16 << 20` |  |
| `ARRAY_MAX` | `usize` | `1 << 20` |  |
| `ARRAY_DEPTH_MAX` | `usize` | `8` |  |
| `ARRAY_TOTAL_MAX` | `usize` | `4 << 20` |  |
| `ALIGNMENT_DEFAULT` | `u64` | `32` |  |
| `ALIGNMENT_MAX` | `u64` | `1 << 20` |  |
| `VERSION` | `u32` | `3` |  |
| `MAX_DIMS` | `usize` | `4` |  |
| `UINT8` | `u32` | `0` | GGUF v3 metadata value type codes |
| `INT8` | `u32` | `1` |  |
| `UINT16` | `u32` | `2` |  |
| `INT16` | `u32` | `3` |  |
| `UINT32` | `u32` | `4` |  |
| `INT32` | `u32` | `5` |  |
| `FLOAT32` | `u32` | `6` |  |
| `BOOL` | `u32` | `7` |  |
| `STRING` | `u32` | `8` |  |
| `ARRAY` | `u32` | `9` |  |
| `UINT64` | `u32` | `10` |  |
| `INT64` | `u32` | `11` |  |
| `FLOAT64` | `u32` | `12` |  |
| `F32` | `u32` | `0` | GGML tensor element/block type codes |
| `F16` | `u32` | `1` |  |
| `Q4_0` | `u32` | `2` |  |
| `Q4_1` | `u32` | `3` |  |
| `Q5_0` | `u32` | `6` |  |
| `Q5_1` | `u32` | `7` |  |
| `Q8_0` | `u32` | `8` |  |
| `Q8_1` | `u32` | `9` |  |
| `Q2_K` | `u32` | `10` |  |
| `Q3_K` | `u32` | `11` |  |
| `Q4_K` | `u32` | `12` |  |
| `Q5_K` | `u32` | `13` |  |
| `Q6_K` | `u32` | `14` |  |
| `Q8_K` | `u32` | `15` |  |
| `I8` | `u32` | `24` |  |
| `I16` | `u32` | `25` |  |
| `I32` | `u32` | `26` |  |
| `I64` | `u32` | `27` |  |
| `F64` | `u32` | `28` |  |
| `BF16` | `u32` | `30` |  |

## Types

### Error

```mach
pub tag Error: u8 {
    io;
    limit;
    magic;
    endian;
    version: u32;
    header_limit;
    kv_limit;
    tensor_limit;
    string_limit;
    array_limit;
    array_depth;
    array_total;
    utf8;
    nul;
    bool_value;
    duplicate_key;
    duplicate_tensor;
    alignment;
    dtype: u32;
    shape;
    overflow;
    overlap;
    bounds;
    foreign;
    nonfinite;
    unsupported_dtype: u32;
    allocation;
    format;
}
```

reason a GGUF file, metadata query, or tensor read failed

### SourceKind

```mach
pub tag SourceKind: u8 {
    none;
    file;
    bytes;
    custom;
}
```

backing storage kind for an opened GGUF file

### Str

```mach
pub rec Str {
    data: *u8;
    len:  usize;
}
```

borrowed UTF-8 byte slice with explicit length (may contain embedded NUL in values)

### ArrayInfo

```mach
pub rec ArrayInfo {
    elem_type:   u32;
    count:       u64;
    data_offset: u64;
    byte_len:    u64;
}
```

location and shape of a top-level metadata array payload inside the header

### Kv

```mach
pub rec Kv {
    key:        Str;
    value_type: u32;
    u64_val:    u64;
    f64_val:    f64;
    str_val:    Str;
    array:      ArrayInfo;
}
```

parsed metadata key-value entry

### TensorInfo

```mach
pub rec TensorInfo {
    name:      Str;
    n_dims:    u32;
    ne:        [MAX_DIMS]u64;
    dtype:     u32;
    offset:    u64;
    byte_size: u64;
}
```

validated metadata describing one tensor in the data section

### File

```mach
pub rec File {
    source:         SourceKind;
    fd:             std.io.stream.File;
    bytes:          Bytes;
    custom:         smll.format.payload.Payload;
    file_size:      u64;
    alignment:      u64;
    data_offset:    u64;
    version:        u32;
    kvs:            *Kv;
    kv_count:       usize;
    kv_index:       std.collections.map.MapKeyed[str, usize];
    kv_indexed:     u1;
    tensors:        *TensorInfo;
    tensor_count:   usize;
    tensor_index:   std.collections.map.MapKeyed[str, usize];
    tensor_indexed: u1;
    pool:           std.allocator.arena.Arena;
    alloc:          std.allocator.Allocator;
}
```

open, validated GGUF v3 file handle

## Functions

### dtype_name

```mach
pub fun dtype_name(dtype: u32) *u8
```

human-readable name for a GGML tensor type code, or "unknown"

### open

```mach
pub fun open(out: *File, path: Path) err[Error]
```

open and validate a GGUF v3 file up to FILE_MAX bytes.
Follows symlinks; the backing file must remain unmodified while File is open.

### open_bytes

```mach
pub fun open_bytes(out: *File, bytes: Bytes) err[Error]
```

open and validate an in-memory GGUF v3 archive up to FILE_MAX bytes

### dnit

```mach
pub fun dnit(f: *File)
```

release resources held by f and reset it to empty (idempotent)

### str_equals

```mach
pub fun str_equals(s: Str, lit: *u8) u1
```

compare a length-delimited Str with a NUL-terminated literal byte for byte

### kv_find

```mach
pub fun kv_find(f: *File, key: *u8) *Kv
```

look up a metadata KV entry by exact key name

### kv_u32

```mach
pub fun kv_u32(f: *File, key: *u8, out: *u32) u1
```

read a UINT32 metadata value

### kv_f32

```mach
pub fun kv_f32(f: *File, key: *u8, out: *f32) u1
```

read a FLOAT32 metadata value

### kv_str

```mach
pub fun kv_str(f: *File, key: *u8, out: *Str) u1
```

read a STRING metadata value

### kv_bool

```mach
pub fun kv_bool(f: *File, key: *u8, out: *u1) u1
```

read a BOOL metadata value

### kv_array_info

```mach
pub fun kv_array_info(f: *File, key: *u8, out: *ArrayInfo) u1
```

read shape and header payload bounds for an ARRAY metadata value

### each_string

```mach
pub fun each_string(f: *File, key: *u8, ctx: ptr, visit: fun(ptr, usize, *u8, usize) err[Error]) err[Error]
```

visit each element of a STRING metadata array in order without retaining the array in memory

### read_array_i32

```mach
pub fun read_array_i32(f: *File, key: *u8, out: *i32, count: usize) err[Error]
```

read an INT32 metadata array into caller-provided buffer of exact length count

### read_array_f32

```mach
pub fun read_array_f32(f: *File, key: *u8, out: *f32, count: usize) err[Error]
```

read a FLOAT32 metadata array into caller-provided buffer of exact length count

### tensor_find

```mach
pub fun tensor_find(f: *File, name: *u8) *TensorInfo
```

look up a tensor descriptor by exact name

### packed_format

```mach
pub fun packed_format(dtype: u32, out: *smll.quant.Format) u1
```

packed format suited to a GGUF tensor type without extra rounding where possible: Q4_0 (int4) and Q8_0 (int8) are
lossless exact transcodes; Q4_1 and Q4_K (int4_min) transcode directly keeping original 4-bit codes while rounding
(scale, min) to bfloat16 RNE (refusing non-finite rounded values); Q5_0, Q5_1, Q5_K, Q6_K, and floating-point types
use int8

| Parameter | |
| :--- | :--- |
| `dtype` | GGML tensor type constant |
| `out` | receives the chosen packed format |
| **returns** | one for loadable types, zero for unsupported types or nil out, leaving @out unchanged |

### validate_tensor_as

```mach
pub fun validate_tensor_as(f: *File, info: *TensorInfo, dims: *usize, rank: usize, dst_dtype: smll.backend.DType) err[Error]
```

validate tensor shape, dtype support (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K), finiteness, and destination representability without a destination tensor

### validate_tensor

```mach
pub fun validate_tensor(f: *File, info: *TensorInfo, x: *smll.tensor.Tensor) err[Error]
```

validate tensor shape, density, dtype support (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K), finiteness, and destination representability pre-write

### transfer_tensor

```mach
pub fun transfer_tensor(f: *File, info: *TensorInfo, x: *smll.tensor.Tensor) err[Error]
```

stream tensor data into x after validate_tensor

### transfer_tensor_rope_unpermute

```mach
pub fun transfer_tensor_rope_unpermute(f: *File, info: *TensorInfo, x: *smll.tensor.Tensor, head_dim: usize) err[Error]
```

stream the rows of a matrix, or the values of a vector, into x with GGUF-interleaved -> HF split-half RoPE row unpermutation after validate_tensor

### pack_tensor

```mach
pub fun pack_tensor(f: *File, info: *TensorInfo, m: *smll.quant.Matrix, head_dim: usize) err[Error]
```

stream a 2D GGUF tensor directly into an allocated quant.Matrix, unpermuting interleaved RoPE rows when head_dim > 0

| Parameter | |
| :--- | :--- |
| `f` | opened GGUF v3 file |
| `info` | tensor descriptor owned by f |
| `m` | preallocated packed destination shaped [outputs, blocks(inputs) * width(format)] |
| `head_dim` | RoPE head width for row unpermutation, or zero to copy rows in order |
| **returns** | ok on success, or the gguf.Error reason on failure |

