[smll](README.md) / **dist**

# smll.dist

synchronous collective communication contract over device-resident tensors. backend transports implement Group callbacks

groups are created by a transport (such as smll.dist.rendezvous.join), bound to one rank and one thread, and released
with dnit before the backing device or transport closes. all_reduce is synchronous and supports ReduceOp.sum and
ReduceOp.mean over transport-validated tensors; fatal errors latch faulted and leave the group permanently unusable

Source: [`src/dist.mach`](../../src/dist.mach)

Uses types from [`smll.backend`](backend.md), [`smll.tensor`](tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`ReduceOp`](#reduceop) | `tag` | elementwise reduction applied across every rank in a collective call |
| [`Error`](#error) | `tag` | outcome of group lifecycle and collective calls |
| [`Group`](#group) | `rec` | one rank's handle into a collective group |

| Functions | |
| :--- | :--- |
| [`all_reduce`](#all_reduce) | reduce src across every rank of g and write the result into dst |
| [`dnit`](#dnit) | detach g from its transport via leave and zero every field |
| [`faulted`](#faulted) | whether a group is permanently faulted |
| [`name`](#name) | static lowercase name of a collective error |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `MAX_TIMEOUT_MS` | `u64` | `0x7fffffffffffffff / 1000` | largest timeout in milliseconds that fits in i64 milliseconds (Timespec.sec * 1000) without overflowing |

## Types

### ReduceOp

```mach
pub tag ReduceOp: u8 {
    sum;
    mean;
}
```

elementwise reduction applied across every rank in a collective call

| Case | Payload | |
| :--- | :--- | :--- |
| `sum` |  | sum of each element across all ranks |
| `mean` |  | arithmetic mean of each element across all ranks |

### Error

```mach
pub tag Error: u8 {
    ok;
    configuration;
    shape;
    dtype;
    alias;
    device;
    peer_rejected;
    mismatch;
    timeout;
    peer_lost;
    faulted;
    backend;
    allocation;
}
```

outcome of group lifecycle and collective calls

| Case | Payload | |
| :--- | :--- | :--- |
| `ok` |  | call succeeded |
| `configuration` |  | invalid group, rendezvous, argument, timeout or re-entrant call |
| `shape` |  | invalid, non-dense, mismatched, overflowing or unavailable tensor storage |
| `dtype` |  | unsupported tensor element representation |
| `alias` |  | partial or overlapping source and destination storage |
| `device` |  | tensor does not reside on the group's device |
| `peer_rejected` |  | this rank passed preflight, but another rank failed preflight |
| `mismatch` |  | ranks disagreed on the collective operation, reduction or tensor descriptor |
| `timeout` |  | deadline expired before the required collective phase completed |
| `peer_lost` |  | a peer departed the rendezvous before the collective completed |
| `faulted` |  | group or rendezvous is permanently faulted from an earlier fatal error |
| `backend` |  | device synchronization or transfer failed |
| `allocation` |  | host staging or metadata allocation failed |

### Group

```mach
pub rec Group {
    context:    ptr;
    device:     *smll.backend.Device;
    world:      usize;
    rank:       usize;
    timeout_ms: u64;
    seq:        u64;
    faulted:    u1;
    last_error: Error;
    busy:       u32;
    all_reduce: fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, ReduceOp, std.chrono.time.Instant) Error;
    leave:      fun(ptr, *Group);
}
```

one rank's handle into a collective group. keep its address stable and use it from one thread

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | transport-owned state passed to callbacks |
| `device` | `*smll.backend.Device` | device bound to this rank for the lifetime of the group |
| `world` | `usize` | total number of ranks in the group |
| `rank` | `usize` | zero-based rank index within 0..world |
| `timeout_ms` | `u64` | per-call deadline budget in milliseconds, in 1..=MAX_TIMEOUT_MS |
| `seq` | `u64` | number of collectives completed or cleanly rejected on this group |
| `faulted` | `u1` | set once a fatal collective error leaves the group unusable |
| `last_error` | `Error` | outcome of the most recent collective call |
| `busy` | `u32` | re-entrancy guard held while a collective callback runs |
| `all_reduce` | `fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, ReduceOp, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst, op, deadline) |
| `leave` | `fun(ptr, *Group)` | transport teardown hook taking (context, group), nil for none |

## Functions

### all_reduce

```mach
pub fun all_reduce(g: *Group, src: *smll.tensor.Tensor, dst: *smll.tensor.Tensor, op: ReduceOp) Error
```

reduce src across every rank of g and write the result into dst

validates group configuration, guards against re-entrant calls on g, checks faulted without advancing seq, and
computes a checked monotonic deadline from g.timeout_ms before invoking g.all_reduce. updates g.last_error to the
returned outcome on deadline failure or callback return

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device, forwarded to transport preflight even when nil |
| `dst` | output tensor on g.device, may match src exactly when the transport allows in-place reduction |
| `op` | reduction operation (sum or mean) agreed upon by every rank |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### dnit

```mach
pub fun dnit(g: *Group)
```

detach g from its transport via leave and zero every field

| Parameter | |
| :--- | :--- |
| `g` | group handle to release, safe when nil or already zeroed |

### faulted

```mach
pub fun faulted(g: *Group) u1
```

whether a group is permanently faulted

| Parameter | |
| :--- | :--- |
| `g` | group handle to inspect, nil reports zero |
| **returns** | one when g is non-nil and faulted, zero otherwise |

### name

```mach
pub fun name(e: Error) *u8
```

static lowercase name of a collective error

| Parameter | |
| :--- | :--- |
| `e` | error case to name |
| **returns** | case name as declared on Error |

