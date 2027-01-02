[smll](../README.md) / [dist](README.md) / **common**

# smll.dist.common

shared internal transport helpers used by smll.dist.rendezvous and smll.dist.tcp

provides group emptiness checks, deadline creation and monotonic classification, sizing and bfloat conversion helpers,
reduction operator and arithmetic dtype helpers, tensor descriptor validation, local collective and point-to-point
preflight, shared P2P chunk size, storage invalidation and versioning, and fixed-rank-order host-staged buffer
reduction over double, single, half, bfloat, and int32 across contiguous pointer arrays and strided record fields

Source: [`src/dist/common.mach`](../../../src/dist/common.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.dist`](../dist.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`TensorDesc`](#tensordesc) | `rec` | validated tensor metadata and inclusive element span for a collective or point-to-point call |

| Functions | |
| :--- | :--- |
| [`group_is_empty`](#group_is_empty) | whether every field of g is in its zeroed/empty state (no active group attachment) |
| [`make_deadline`](#make_deadline) | convert timeout_ms into a normalized monotonic deadline without wrapping i64 nanoseconds or seconds |
| [`check_deadline`](#check_deadline) | classify the current monotonic clock relative to deadline |
| [`bytes_to_words`](#bytes_to_words) | number of 8-byte u64 words required to hold bytes (caller bounds bytes \<= MAX_USIZE - 7) |
| [`bfloat_to_f32`](#bfloat_to_f32) | widen a stored bfloat16 bit pattern into binary32 |
| [`f32_to_bfloat`](#f32_to_bfloat) | round a binary32 value to bfloat16 (ties to even), preserving and quieting NaNs before applying bias |
| [`reduce_op_code`](#reduce_op_code) | encode a public ReduceOp tag into its transport wire code |
| [`is_arith_dtype`](#is_arith_dtype) | whether dtype participates in arithmetic reductions (all backend dtypes except int8 and uint8) |
| [`check_tensor_desc`](#check_tensor_desc) | validate pointer chain, backing device, and checked element reach for one tensor |
| [`preflight_local`](#preflight_local) | validate collective operation arguments, src, and dst locally so every rank can still join preflight |
| [`preflight_p2p_src`](#preflight_p2p_src) | validate point-to-point source tensor across all seven dtypes (T.bind and T.sever accepted) |
| [`preflight_p2p_dst`](#preflight_p2p_dst) | validate point-to-point destination tensor (adds owned-storage requirement over preflight_p2p_src) |
| [`preflight_all_to_all_v`](#preflight_all_to_all_v) | validate variable-split all_to_all_v arguments and snapshotted count arrays locally |
| [`mark_unusable`](#mark_unusable) | mark dst, its root storage, and every severed view chained off root as unloaded (never released) |
| [`bump_storage_version`](#bump_storage_version) | advance version on s and its root storage when distinct |
| [`reduce_staged`](#reduce_staged) | reduce world host-staged rank buffers in fixed rank order 0..world-1 into rank 0's buffer |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `OP_ALL_REDUCE` | `u8` | `1` | collective opcode identifying all_reduce |
| `OP_ALL_GATHER` | `u8` | `2` | collective opcode identifying all_gather |
| `OP_REDUCE_SCATTER` | `u8` | `3` | collective opcode identifying reduce_scatter |
| `OP_BROADCAST` | `u8` | `4` | collective opcode identifying broadcast |
| `OP_ALL_TO_ALL` | `u8` | `5` | collective opcode identifying all_to_all |
| `OP_ALL_TO_ALL_V` | `u8` | `6` | collective opcode identifying all_to_all_v |
| `REDUCE_SUM` | `u8` | `0` | reduction wire code identifying sum |
| `REDUCE_MEAN` | `u8` | `1` | reduction wire code identifying mean |
| `REDUCE_MIN` | `u8` | `2` | reduction wire code identifying min |
| `REDUCE_MAX` | `u8` | `3` | reduction wire code identifying max |
| `DEADLINE_OK` | `u8` | `0` | deadline classification indicating the monotonic clock is strictly before the deadline |
| `DEADLINE_EXPIRED` | `u8` | `1` | deadline classification indicating the monotonic clock has reached or passed the deadline |
| `DEADLINE_CLOCK_ERR` | `u8` | `2` | deadline classification indicating the monotonic clock could not be read or returned invalid bounds |
| `P2P_CHUNK_BYTES` | `usize` | `65536` | maximum byte count transferred per chunk in directed point-to-point staging |

## Types

### TensorDesc

```mach
pub rec TensorDesc {
    dtype: smll.backend.DType;
    first: usize;
    last:  usize;
    bytes: usize;
}
```

validated tensor metadata and inclusive element span for a collective or point-to-point call

| Field | Type | |
| :--- | :--- | :--- |
| `dtype` | `smll.backend.DType` | element representation of the backing buffer |
| `first` | `usize` | first element offset in the backing buffer |
| `last` | `usize` | last reachable element offset in the backing buffer |
| `bytes` | `usize` | exact dense byte count of the tensor elements |

## Functions

### group_is_empty

```mach
pub fun group_is_empty(g: *smll.dist.Group) u1
```

whether every field of g is in its zeroed/empty state (no active group attachment)

| Parameter | |
| :--- | :--- |
| `g` | group handle to inspect (must be non-nil) |
| **returns** | one when every field of g is zeroed/empty, zero otherwise |

### make_deadline

```mach
pub fun make_deadline(timeout_ms: u64, out: *std.chrono.time.Instant) smll.dist.Error
```

convert timeout_ms into a normalized monotonic deadline without wrapping i64 nanoseconds or seconds

| Parameter | |
| :--- | :--- |
| `timeout_ms` | timeout budget in 1..=MAX_TIMEOUT_MS |
| `out` | destination instant written only on ok |
| **returns** | ok on success, configuration on invalid arguments or overflow, or backend on clock failure |

### check_deadline

```mach
pub fun check_deadline(deadline: std.chrono.time.Instant) u8
```

classify the current monotonic clock relative to deadline

| Parameter | |
| :--- | :--- |
| `deadline` | target monotonic instant to compare against now |
| **returns** | DEADLINE_OK if now \< deadline, DEADLINE_EXPIRED if now >= deadline, or DEADLINE_CLOCK_ERR on clock error |

### bytes_to_words

```mach
pub fun bytes_to_words(bytes: usize) usize
```

number of 8-byte u64 words required to hold bytes (caller bounds bytes \<= MAX_USIZE - 7)

| Parameter | |
| :--- | :--- |
| `bytes` | byte count bounded by MAX_USIZE - 7 |
| **returns** | ceiling division of bytes by 8 |

### bfloat_to_f32

```mach
pub fun bfloat_to_f32(bits: u16) f32
```

widen a stored bfloat16 bit pattern into binary32

| Parameter | |
| :--- | :--- |
| `bits` | bfloat16 bit pattern |
| **returns** | equivalent binary32 value |

### f32_to_bfloat

```mach
pub fun f32_to_bfloat(value: f32) u16
```

round a binary32 value to bfloat16 (ties to even), preserving and quieting NaNs before applying bias

| Parameter | |
| :--- | :--- |
| `value` | binary32 input value |
| **returns** | rounded bfloat16 bit pattern |

### reduce_op_code

```mach
pub fun reduce_op_code(op: smll.dist.ReduceOp) u8
```

encode a public ReduceOp tag into its transport wire code

| Parameter | |
| :--- | :--- |
| `op` | reduction operator tag |
| **returns** | REDUCE_SUM, REDUCE_MEAN, REDUCE_MIN, or REDUCE_MAX |

### is_arith_dtype

```mach
pub fun is_arith_dtype(dtype: smll.backend.DType) u1
```

whether dtype participates in arithmetic reductions (all backend dtypes except int8 and uint8)

| Parameter | |
| :--- | :--- |
| `dtype` | backend element dtype to inspect |
| **returns** | one for double, single, half, bfloat, or int32; zero for int8 or uint8 |

### check_tensor_desc

```mach
pub fun check_tensor_desc(x: *smll.tensor.Tensor, device: *smll.backend.Device, out: *TensorDesc) smll.dist.Error
```

validate pointer chain, backing device, and checked element reach for one tensor

| Parameter | |
| :--- | :--- |
| `x` | tensor to validate (must be non-nil) |
| `device` | expected backing device |
| `out` | destination descriptor written only on ok |
| **returns** | ok on success, device on device mismatch, or shape on invalid storage, rank, dims, strides, or overflow |

### preflight_local

```mach
pub fun preflight_local(
    op: u8,
    rank: usize,
    world: usize,
    root: usize,
    src: *smll.tensor.Tensor,
    dst: *smll.tensor.Tensor,
    device: *smll.backend.Device,
    src_desc: *TensorDesc,
    dst_desc: *TensorDesc,
    per_rank_count: *usize,
) smll.dist.Error
```

validate collective operation arguments, src, and dst locally so every rank can still join preflight

| Parameter | |
| :--- | :--- |
| `op` | collective opcode (OP_ALL_REDUCE, OP_ALL_GATHER, OP_REDUCE_SCATTER, OP_BROADCAST, or OP_ALL_TO_ALL) |
| `rank` | caller rank index |
| `world` | total rank count |
| `root` | broadcast root rank (ignored for non-broadcast ops) |
| `src` | source tensor (ignored on non-root broadcast) |
| `dst` | destination tensor |
| `device` | expected backing device for this rank |
| `src_desc` | output source descriptor |
| `dst_desc` | output destination descriptor |
| `per_rank_count` | output per-rank element count |
| **returns** | ok on success, or configuration, device, dtype, alias, or shape on local rejection |

### preflight_p2p_src

```mach
pub fun preflight_p2p_src(src: *smll.tensor.Tensor, device: *smll.backend.Device, out_desc: *TensorDesc) smll.dist.Error
```

validate point-to-point source tensor across all seven dtypes (T.bind and T.sever accepted)

| Parameter | |
| :--- | :--- |
| `src` | source tensor to validate |
| `device` | expected backing device for this rank |
| `out_desc` | output source descriptor written only on ok |
| **returns** | ok on success, or configuration, device, or shape on local rejection |

### preflight_p2p_dst

```mach
pub fun preflight_p2p_dst(dst: *smll.tensor.Tensor, device: *smll.backend.Device, out_desc: *TensorDesc) smll.dist.Error
```

validate point-to-point destination tensor (adds owned-storage requirement over preflight_p2p_src)

| Parameter | |
| :--- | :--- |
| `dst` | destination tensor to validate |
| `device` | expected backing device for this rank |
| `out_desc` | output destination descriptor written only on ok |
| **returns** | ok on success, or configuration, device, or shape on local rejection |

### preflight_all_to_all_v

```mach
pub fun preflight_all_to_all_v(
    world: usize,
    src: *smll.tensor.Tensor,
    dst: *smll.tensor.Tensor,
    dtype: smll.backend.DType,
    device: *smll.backend.Device,
    send_counts: *usize,
    recv_counts: *usize,
    send_byte_offs: *usize,
    recv_byte_offs: *usize,
    src_desc: *TensorDesc,
    dst_desc: *TensorDesc,
) smll.dist.Error
```

validate variable-split all_to_all_v arguments and snapshotted count arrays locally

| Parameter | |
| :--- | :--- |
| `world` | total rank count |
| `src` | source tensor (must be nil when send counts sum to zero, non-nil otherwise) |
| `dst` | destination tensor (must be nil when recv counts sum to zero, non-nil otherwise) |
| `dtype` | explicit common element representation across all ranks and non-empty tensors |
| `device` | expected backing device for this rank |
| `send_counts` | caller-snapshotted array of world send element counts |
| `recv_counts` | caller-snapshotted array of world receive element counts |
| `send_byte_offs` | output array of world checked send byte offsets |
| `recv_byte_offs` | output array of world checked receive byte offsets |
| `src_desc` | output source descriptor written only on ok (preserves explicit dtype when empty) |
| `dst_desc` | output destination descriptor written only on ok (preserves explicit dtype when empty) |
| **returns** | ok on success, or configuration, dtype, device, alias, or shape on local rejection |

### mark_unusable

```mach
pub fun mark_unusable(dst: *smll.tensor.Tensor)
```

mark dst, its root storage, and every severed view chained off root as unloaded (never released)

| Parameter | |
| :--- | :--- |
| `dst` | destination tensor to invalidate, safe when nil or missing storage |

### bump_storage_version

```mach
pub fun bump_storage_version(s: *smll.tensor.Storage)
```

advance version on s and its root storage when distinct

| Parameter | |
| :--- | :--- |
| `s` | storage handle to bump, safe when nil |

### reduce_staged

```mach
pub fun reduce_staged(first_ptr: *u8, ptr_stride: usize, world: usize, count: usize, dtype: smll.backend.DType, rop: smll.dist.ReduceOp) u1
```

reduce world host-staged rank buffers in fixed rank order 0..world-1 into rank 0's buffer

| Parameter | |
| :--- | :--- |
| `first_ptr` | address of rank 0's *u64 staging pointer slot (aligned to *u64) |
| `ptr_stride` | byte stride between consecutive *u64 staging pointer slots (multiple of and >= $size_of(*u64)) |
| `world` | positive number of rank buffers |
| `count` | positive number of elements per rank buffer |
| `dtype` | arithmetic element dtype (double, single, half, bfloat, or int32) |
| `rop` | reduction operator (sum, mean, min, or max) |
| **returns** | one on success, zero if any pointer, stride, count, world, overflow, or dtype check fails |

