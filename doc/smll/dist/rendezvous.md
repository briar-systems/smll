[smll](../README.md) / [dist](README.md) / **rendezvous**

# smll.dist.rendezvous

in-process host-staged rendezvous transport implementing smll.dist collective and directed point-to-point groups

initialize one Rendezvous with init, attach one Group per rank with join (exclusive rank ownership, unique non-HOST
device per rank), run synchronous all_reduce, all_gather, reduce_scatter, broadcast, all_to_all, and all_to_all_v calls
(sum, mean, min, or max over double, single, half, bfloat, and int32 for reductions; all seven backend dtypes including
int8 and uint8 for all_gather, broadcast, all_to_all, and all_to_all_v; broadcast ignores non-root src and validates
root collectively; all_to_all_v uses explicit dtype, nil tensors on empty sides, and snapshotted count arrays), and run synchronous directed
send and recv transfers across all seven raw byte-preserving dtypes chunked at P2P_CHUNK_BYTES over a world-sized pool
with on-demand per-pair counters disjoint from Group.seq. call smll.dist.dnit on every group, wait for all worker
threads touching the rendezvous to exit, and then release it with close. recoverable preflight errors (including agreed
out-of-range broadcast root and receiver scratch OOM) return peer_rejected to healthy peers without faulting; fatal
errors (mismatch, timeout, peer_lost, backend write/drain failures) latch permanently across collectives and point-to-point
transfers, run a cleanup drain after partial uploads, and mark dst and its severed views unloaded once output writes start

Source: [`src/dist/rendezvous.mach`](../../../src/dist/rendezvous.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.dist`](../dist.md).

| Type | | |
| :--- | :--- | :--- |
| [`Rendezvous`](#rendezvous) | `rec` | shared rendezvous coordinating world threads of one process |

| Functions | |
| :--- | :--- |
| [`init`](#init) | initialize r to coordinate world ranks using alloc |
| [`join`](#join) | attach g to rank on r bound to device with per-call timeout_ms |
| [`close`](#close) | mark r closed, fault active pending operations with peer_lost, and release backing memory once idle |
| [`world`](#world) | number of ranks configured on r |
| [`faulted`](#faulted) | whether r is permanently faulted |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `P2P_CHUNK_BYTES` | `usize` | `C.P2P_CHUNK_BYTES` | maximum byte count moved per host-staged backend transfer during send and recv |

## Types

### Rendezvous

```mach
pub rec Rendezvous {
    alloc:           std.allocator.Allocator;
    world:           usize;
    ranks:           *RankSlot;
    entries:         *RankEntry;
    gens:            [2]Generation;
    next_seq:        u64;
    active_groups:   usize;
    lock:            Mutex;
    changed:         Condition;
    initialized:     u1;
    closed:          u1;
    faulted:         u1;
    fault_error:     smll.dist.Error;
    fault_seq:       u64;
    p2p_pool:        *P2PTransfer;
    p2p_counters:    *P2PCounter;
    p2p_counter_len: usize;
    p2p_counter_cap: usize;
    active_p2p_refs: usize;
    fault_is_p2p:    u1;
    fault_src:       usize;
    fault_dst:       usize;
}
```

shared rendezvous coordinating world threads of one process. keep its address stable until close succeeds

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | allocator owning rank slots, entries, point-to-point state and staging buffers |
| `world` | `usize` | number of ranks coordinated by this rendezvous |
| `ranks` | `*RankSlot` | per-rank claim, active and bound-device table |
| `entries` | `*RankEntry` | backing per-generation entry matrix (2 * world) |
| `gens` | `[2]Generation` | double-buffered collective generations so late waiters cannot corrupt the next sequence |
| `next_seq` | `u64` | sequence number assigned to the next collective |
| `active_groups` | `usize` | count of currently joined groups preventing close |
| `lock` | `Mutex` | mutex protecting all mutable rendezvous state |
| `changed` | `Condition` | condition broadcast on phase, fault, arrival, completion and departure changes |
| `initialized` | `u1` | set once init succeeds |
| `closed` | `u1` | set when close is called or a group leaves; zeroed once close releases resources |
| `faulted` | `u1` | sticky fatal-failure latch |
| `fault_error` | `smll.dist.Error` | first fatal error that faulted the rendezvous |
| `fault_seq` | `u64` | collective or point-to-point sequence at which fault_error occurred |
| `p2p_pool` | `*P2PTransfer` | world-sized pool of in-flight directed point-to-point transfers (nil when world == 1) |
| `p2p_counters` | `*P2PCounter` | open-addressed table of directed (src_rank, dst_rank) sequence counters allocated on demand |
| `p2p_counter_len` | `usize` | count of used slots in p2p_counters |
| `p2p_counter_cap` | `usize` | total slot capacity of p2p_counters (power of two when non-zero) |
| `active_p2p_refs` | `usize` | count of active caller references across p2p_pool preventing close |
| `fault_is_p2p` | `u1` | set when the first fatal fault originated from a directed point-to-point transfer |
| `fault_src` | `usize` | source rank of the faulting directed point-to-point transfer when fault_is_p2p is set |
| `fault_dst` | `usize` | destination rank of the faulting directed point-to-point transfer when fault_is_p2p is set |

## Functions

### init

```mach
pub fun init(r: *Rendezvous, alloc: *std.allocator.Allocator, world: usize) smll.dist.Error
```

initialize r to coordinate world ranks using alloc

alloc's backing state must outlive r until close succeeds, and custom allocator callbacks must not call back into
smll.dist.rendezvous (r.lock is held across staging allocations and frees). keep r at a stable address for its
entire lifetime

| Parameter | |
| :--- | :--- |
| `r` | destination rendezvous at a stable address |
| `alloc` | allocator whose backing outlives r (both fn_allocate and fn_deallocate required) |
| `world` | positive rank count |
| **returns** | ok on success, configuration on invalid arguments or overflow, or allocation on failure |

### join

```mach
pub fun join(r: *Rendezvous, g: *smll.dist.Group, rank: usize, device: *smll.backend.Device, timeout_ms: u64) smll.dist.Error
```

attach g to rank on r bound to device with per-call timeout_ms

each rank may be claimed at most once over the lifetime of r and belongs exclusively to one thread. g must be an
empty/zeroed D.Group (or one already released via smll.dist.dnit); a non-empty g is rejected with configuration
without modifying g. attaches all_reduce, all_gather, reduce_scatter, broadcast, all_to_all, all_to_all_v, send, recv, and leave. non-HOST
devices cannot be bound to more than one active rank simultaneously; ranks sharing cpu.HOST must pass disjoint dst
buffers across ranks. dst must be backed by owned storage (borrowed T.bind or cross-tape T.gradient_view storage is
rejected with shape). all_gather, reduce_scatter, all_to_all, and non-empty all_to_all_v disallow same-buffer aliasing; all_reduce and broadcast allow
exact full-dense in-place operation, and broadcast ignores non-root src. call smll.dist.dnit on g before closing r
or device

| Parameter | |
| :--- | :--- |
| `r` | initialized open rendezvous |
| `g` | empty/zeroed destination group handle at a stable address, left untouched on refusal |
| `rank` | unclaimed rank index in 0..world |
| `device` | live device supporting transfer (and synchronize when pending), unique per rank unless cpu.HOST |
| `timeout_ms` | per-call timeout in 1..=MAX_TIMEOUT_MS |
| **returns** | ok on success, faulted when r is already faulted, or configuration without retaining attachments |

### close

```mach
pub fun close(r: *Rendezvous) u1
```

mark r closed, fault active pending operations with peer_lost, and release backing memory once idle

all worker threads that may touch r must have exited before the final close that zeroes r

| Parameter | |
| :--- | :--- |
| `r` | rendezvous to close, safe on nil |
| **returns** | one when released and zeroed, zero when nil, uninitialized, or groups, generation refs, or point-to-point refs remain active |

### world

```mach
pub fun world(r: *Rendezvous) usize
```

number of ranks configured on r

| Parameter | |
| :--- | :--- |
| `r` | rendezvous to inspect, nil reports zero |
| **returns** | configured world size, or zero when nil or uninitialized |

### faulted

```mach
pub fun faulted(r: *Rendezvous) u1
```

whether r is permanently faulted

| Parameter | |
| :--- | :--- |
| `r` | rendezvous to inspect, nil reports zero |
| **returns** | one when non-nil, initialized and faulted, zero otherwise |

