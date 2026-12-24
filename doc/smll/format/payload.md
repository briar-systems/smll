[smll](../README.md) / [format](README.md) / **payload**

# smll.format.payload

streaming payload readers, representability checks, and chunked tensor transfers shared by model loaders

Source: [`src/format/payload.mach`](../../../src/format/payload.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Payload`](#payload) | `rec` | bytes of an archive at an offset |
| [`Check`](#check) | `tag` | outcome of checking a payload's representability |

| Functions | |
| :--- | :--- |
| [`read_exact_at`](#read_exact_at) | read exactly len bytes at offset, looping over short reads and failing on EOF or overflow |
| [`memory_read`](#memory_read) | read bytes directly from an in-memory Bytes archive without copying |
| [`memory_payload`](#memory_payload) | wrap an in-memory Bytes span as a zero-copy Payload |
| [`file_read`](#file_read) | read bytes from an open file into a caller-supplied buffer |
| [`file_payload`](#file_payload) | wrap an open file and its verified byte size as a streaming Payload |
| [`read_stretch`](#read_stretch) | return readable bytes for a stretch, keeping zero-copy sources allocation-free and lazily allocating one reused chunk buffer otherwise |
| [`representable_slice`](#representable_slice) | check the rounded value as well as the source for a contiguous slice of elements |
| [`verify_payload_representable`](#verify_payload_representable) | validate finite/narrowing representability across element-aligned stretches from a Payload, distinguishing I/O from data errors |
| [`check_payload_representable`](#check_payload_representable) | validate finite/narrowing representability across element-aligned stretches from a Payload |
| [`transfer_tensor`](#transfer_tensor) | transfer one tensor's elements from a Payload into storage, reading straight into host-mapped equal-precision storage or streaming stretches otherwise |
| [`transfer_parameter`](#transfer_parameter) | transfer one parameter's elements from a Payload into storage |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `CHUNK_BYTES` | `usize` | `4 << 20` | streaming buffer and direct-read chunk size in bytes |
| `MAX_OFFSET` | `u64` | `0x7fffffffffffffff` | largest signed 63-bit file offset accepted by POSIX and Windows |
| `READ_MAX_BYTES` | `usize` | `0x7ffff000` | per-call cap keeping file.read_at below Darwin XNU pread INT_MAX |
| `EXPONENT` | `u64` | `0x7ff0000000000000` | IEEE 754 binary64 exponent mask for Inf/NaN checks |
| `INT_LOW` | `f64` | `-2147483648.0` | smallest value representable as i32 |
| `INT_HIGH` | `f64` | `2147483647.0` | largest value representable as i32 |
| `INT8_LOW` | `f64` | `-128.0` | smallest value representable as i8 |
| `INT8_HIGH` | `f64` | `127.0` | largest value representable as i8 |
| `UINT8_HIGH` | `f64` | `255.0` | largest value representable as u8 |

## Types

### Payload

```mach
pub rec Payload {
    context: ptr;
    size:    u64;
    read:    fun(ptr, *u8, u64, usize) *u8;
}
```

bytes of an archive at an offset

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | source state passed to read |
| `size` | `u64` | total archive size in bytes |
| `read` | `fun(ptr, *u8, u64, usize) *u8` | returns length readable bytes at offset, either its own memory or buffer once filled, nil on failure |

### Check

```mach
pub tag Check: u8 {
    ok;
    read;
    invalid;
}
```

outcome of checking a payload's representability

| Case | Payload | |
| :--- | :--- | :--- |
| `ok` |  | every element is finite and representable in the destination precision |
| `read` |  | reading or indexing the payload failed |
| `invalid` |  | an element is non-finite or overflows the destination precision |

## Functions

### read_exact_at

```mach
pub fun read_exact_at(f: *std.io.stream.File, buf: *u8, len: usize, offset: u64) u1
```

read exactly len bytes at offset, looping over short reads and failing on EOF or overflow

| Parameter | |
| :--- | :--- |
| `f` | open regular file handle |
| `buf` | destination buffer of at least len bytes |
| `len` | number of bytes to read |
| `offset` | starting file offset in bytes |
| **returns** | one on success, zero on error, EOF, or offset overflow |

### memory_read

```mach
pub fun memory_read(context: ptr, buf: *u8, offset: u64, len: usize) *u8
```

read bytes directly from an in-memory Bytes archive without copying

| Parameter | |
| :--- | :--- |
| `context` | pointer to a Bytes span |
| `buf` | unused caller buffer (zero-copy) |
| `offset` | starting byte offset |
| `len` | number of bytes requested |
| **returns** | pointer inside the Bytes span, or nil if out of bounds |

### memory_payload

```mach
pub fun memory_payload(bytes: *Bytes) Payload
```

wrap an in-memory Bytes span as a zero-copy Payload

| Parameter | |
| :--- | :--- |
| `bytes` | pointer to a Bytes span valid for the lifetime of the Payload |
| **returns** | Payload backed by memory_read |

### file_read

```mach
pub fun file_read(context: ptr, buf: *u8, offset: u64, len: usize) *u8
```

read bytes from an open file into a caller-supplied buffer

| Parameter | |
| :--- | :--- |
| `context` | pointer to an open stream.File |
| `buf` | destination buffer of at least len bytes |
| `offset` | starting file offset in bytes |
| `len` | number of bytes requested |
| **returns** | buf on success, nil on failure |

### file_payload

```mach
pub fun file_payload(f: *std.io.stream.File, file_size: u64) Payload
```

wrap an open file and its verified byte size as a streaming Payload

| Parameter | |
| :--- | :--- |
| `f` | pointer to an open stream.File valid for the lifetime of the Payload |
| `file_size` | total file size in bytes |
| **returns** | Payload backed by file_read |

### read_stretch

```mach
pub fun read_stretch(payload: Payload, chunk_slot: **u8, scratch: *smll.tensor.Tape, offset: u64, len: usize) *u8
```

return readable bytes for a stretch, keeping zero-copy sources allocation-free and lazily allocating one reused chunk buffer otherwise

| Parameter | |
| :--- | :--- |
| `payload` | source payload |
| `chunk_slot` | pointer to a lazily allocated CHUNK_BYTES buffer slot |
| `scratch` | tape owning the lazy chunk buffer |
| `offset` | starting byte offset |
| `len` | number of bytes requested (at most CHUNK_BYTES for buffered sources) |
| **returns** | pointer to len readable bytes, or nil on failure |

### representable_slice

```mach
pub fun representable_slice(data: *u8, from: smll.backend.DType, to: smll.backend.DType, count: usize) u1
```

check the rounded value as well as the source for a contiguous slice of elements

where the destination holds every finite value of the source, only the exponents are read

| Parameter | |
| :--- | :--- |
| `data` | source bytes containing count packed elements of type from |
| `from` | source element type |
| `to` | destination element type |
| `count` | number of elements to check |
| **returns** | one if every element and its rounded destination value are finite and in range |

### verify_payload_representable

```mach
pub fun verify_payload_representable(payload: Payload, chunk_slot: **u8, scratch: *smll.tensor.Tape, offset: u64, from: smll.backend.DType, to: smll.backend.DType, count: usize) Check
```

validate finite/narrowing representability across element-aligned stretches from a Payload, distinguishing I/O from data errors

| Parameter | |
| :--- | :--- |
| `payload` | source payload |
| `chunk_slot` | pointer to a lazily allocated CHUNK_BYTES buffer slot |
| `scratch` | tape owning the lazy chunk buffer |
| `offset` | starting byte offset of the tensor data |
| `from` | source element type |
| `to` | destination element type |
| `count` | number of elements to validate |
| **returns** | Check.ok when all elements are representable, Check.read on read/overflow error, Check.invalid on non-finite/overflowing element |

### check_payload_representable

```mach
pub fun check_payload_representable(payload: Payload, chunk_slot: **u8, scratch: *smll.tensor.Tape, offset: u64, from: smll.backend.DType, to: smll.backend.DType, count: usize) u1
```

validate finite/narrowing representability across element-aligned stretches from a Payload

| Parameter | |
| :--- | :--- |
| `payload` | source payload |
| `chunk_slot` | pointer to a lazily allocated CHUNK_BYTES buffer slot |
| `scratch` | tape owning the lazy chunk buffer |
| `offset` | starting byte offset of the tensor data |
| `from` | source element type |
| `to` | destination element type |
| `count` | number of elements to validate |
| **returns** | one if all elements are representable, zero on read error, overflow, or invalid value |

### transfer_tensor

```mach
pub fun transfer_tensor(payload: Payload, chunk_slot: **u8, scratch: *smll.tensor.Tape, x: *smll.tensor.Tensor, offset: u64, from: smll.backend.DType, count: usize) u1
```

transfer one tensor's elements from a Payload into storage, reading straight into host-mapped equal-precision storage or streaming stretches otherwise

| Parameter | |
| :--- | :--- |
| `payload` | source payload |
| `chunk_slot` | pointer to a lazily allocated CHUNK_BYTES buffer slot |
| `scratch` | tape owning the lazy chunk buffer |
| `x` | destination tensor |
| `offset` | starting byte offset of the tensor data |
| `from` | source element type |
| `count` | number of elements to transfer |
| **returns** | one on success, zero on read error, overflow, or unpack failure |

### transfer_parameter

```mach
pub fun transfer_parameter(payload: Payload, chunk_slot: **u8, scratch: *smll.tensor.Tape, param: *Parameter, offset: u64, from: smll.backend.DType, count: usize) u1
```

transfer one parameter's elements from a Payload into storage

| Parameter | |
| :--- | :--- |
| `payload` | source payload |
| `chunk_slot` | pointer to a lazily allocated CHUNK_BYTES buffer slot |
| `scratch` | tape owning the lazy chunk buffer |
| `param` | destination model parameter |
| `offset` | starting byte offset of the parameter data |
| `from` | source element type |
| `count` | number of elements to transfer |
| **returns** | one on success, zero if param is nil or transfer fails |

