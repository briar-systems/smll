[smll](README.md) / **dist**

# smll.dist

synchronous collective, gradient synchronization, consensus optimizer step, and directed point-to-point communication
contract over device-resident tensors. backend transports implement Group callbacks

groups are created by a transport (such as smll.dist.rendezvous.join), bound to one rank and one thread, and released
with dnit before the backing device or transport closes. all_reduce, all_gather, reduce_scatter, broadcast (with
explicit root), all_to_all, and all_to_all_v are synchronous collectives with ReduceOp.sum, ReduceOp.mean,
ReduceOp.min, and ReduceOp.max reductions;
sync_gradients coordinates manifest agreement, presence masking, and mean gradient reduction across model parameters;
step and scaled_step coordinate consensus optimizer steps returning StepOutcome (named by step_name);
send and recv are synchronous directed point-to-point transfers over raw byte-preserving tensors with peer-pair
sequence spaces disjoint from Group.seq; fatal errors latch faulted and leave the group permanently unusable

Source: [`src/dist.mach`](../../src/dist.mach)

Uses types from [`smll.backend`](backend.md), [`smll.nn`](nn.md), [`smll.optim`](optim.md), [`smll.tensor`](tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`ReduceOp`](#reduceop) | `tag` | elementwise reduction applied across every rank in a collective call |
| [`Error`](#error) | `tag` | outcome of group lifecycle, collective, and point-to-point calls |
| [`StepOutcome`](#stepoutcome) | `tag` | outcome of a consensus optimizer step across a group |
| [`Group`](#group) | `rec` | one rank's handle into a communication group |

| Functions | |
| :--- | :--- |
| [`all_reduce`](#all_reduce) | reduce src across every rank of g and write the result into dst |
| [`all_gather`](#all_gather) | gather src from every rank of g and concatenate into dst in rank order |
| [`reduce_scatter`](#reduce_scatter) | reduce src across every rank of g and scatter each rank's slice into dst |
| [`broadcast`](#broadcast) | broadcast src from root across every rank of g and write the result into dst |
| [`all_to_all`](#all_to_all) | exchange equal-sized slices between every pair of ranks in g |
| [`all_to_all_v`](#all_to_all_v) | exchange variable-sized slices between every pair of ranks in g |
| [`send`](#send) | send src directly to dst_rank on a per-pair sequence space disjoint from g.seq |
| [`recv`](#recv) | receive into dst directly from src_rank on a per-pair sequence space disjoint from g.seq |
| [`sync_gradients`](#sync_gradients) | average trainable parameter gradients across every rank of g using deterministic dtype-grouped buckets |
| [`step`](#step) | run a consensus optimizer step across every rank of g |
| [`scaled_step`](#scaled_step) | run a consensus dynamically scaled optimizer step across every rank of g |
| [`dnit`](#dnit) | detach g from its transport via leave and zero every field |
| [`faulted`](#faulted) | whether a group is permanently faulted |
| [`name`](#name) | static lowercase name of a collective error |
| [`step_name`](#step_name) | static lowercase name of a consensus step outcome |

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
    min;
    max;
}
```

elementwise reduction applied across every rank in a collective call

| Case | Payload | |
| :--- | :--- | :--- |
| `sum` |  | sum of each element across all ranks |
| `mean` |  | arithmetic mean of each element across all ranks |
| `min` |  | minimum of each element across all ranks |
| `max` |  | maximum of each element across all ranks |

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

outcome of group lifecycle, collective, and point-to-point calls

| Case | Payload | |
| :--- | :--- | :--- |
| `ok` |  | call succeeded |
| `configuration` |  | invalid group, rendezvous, argument, timeout or re-entrant call |
| `shape` |  | invalid, non-dense, mismatched, overflowing or unavailable tensor storage |
| `dtype` |  | unsupported tensor element representation |
| `alias` |  | partial or overlapping source and destination storage |
| `device` |  | tensor does not reside on the group's device |
| `peer_rejected` |  | this rank passed preflight, but another rank failed preflight |
| `mismatch` |  | ranks disagreed on the collective operation, reduction, root, or tensor descriptor |
| `timeout` |  | deadline expired before the required phase completed |
| `peer_lost` |  | a peer departed the rendezvous before the operation completed |
| `faulted` |  | group or rendezvous is permanently faulted from an earlier fatal error |
| `backend` |  | device synchronization or transfer failed |
| `allocation` |  | host staging or metadata allocation failed |

### StepOutcome

```mach
pub tag StepOutcome: u8 {
    failed_clean;
    skipped;
    applied;
    commit_uncertain;
    commit_failed;
}
```

outcome of a consensus optimizer step across a group

| Case | Payload | |
| :--- | :--- | :--- |
| `failed_clean` |  | pre-step rejection or unanimous abort without committing or faulting |
| `skipped` |  | consensus skip on non-finite proposal without committing or faulting |
| `applied` |  | update committed, synchronized, and acknowledged by every rank |
| `commit_uncertain` |  | group is faulted or failed before commit completion was established |
| `commit_failed` |  | local commit ran, but sync or post-commit acknowledgement failed and faulted the group |

### Group

```mach
pub rec Group {
    context:        ptr;
    device:         *smll.backend.Device;
    world:          usize;
    rank:           usize;
    timeout_ms:     u64;
    seq:            u64;
    faulted:        u1;
    last_error:     Error;
    busy:           u32;
    all_reduce:     fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, ReduceOp, std.chrono.time.Instant) Error;
    all_gather:     fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, std.chrono.time.Instant) Error;
    reduce_scatter: fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, ReduceOp, std.chrono.time.Instant) Error;
    broadcast:      fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, usize, std.chrono.time.Instant) Error;
    all_to_all:     fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, std.chrono.time.Instant) Error;
    all_to_all_v:   fun(ptr, *Group, *smll.tensor.Tensor, *usize, *smll.tensor.Tensor, *usize, smll.backend.DType, std.chrono.time.Instant) Error;
    send:           fun(ptr, *Group, *smll.tensor.Tensor, usize, std.chrono.time.Instant) Error;
    recv:           fun(ptr, *Group, *smll.tensor.Tensor, usize, std.chrono.time.Instant) Error;
    leave:          fun(ptr, *Group);
}
```

one rank's handle into a communication group. keep its address stable and use it from one thread

| Field | Type | |
| :--- | :--- | :--- |
| `context` | `ptr` | transport-owned state passed to callbacks |
| `device` | `*smll.backend.Device` | device bound to this rank for the lifetime of the group |
| `world` | `usize` | total number of ranks in the group |
| `rank` | `usize` | zero-based rank index within 0..world |
| `timeout_ms` | `u64` | per-call deadline budget in milliseconds, in 1..=MAX_TIMEOUT_MS |
| `seq` | `u64` | number of collectives completed or cleanly rejected on this group |
| `faulted` | `u1` | set once a fatal collective or point-to-point error leaves the group unusable |
| `last_error` | `Error` | outcome of the most recent collective or point-to-point call |
| `busy` | `u32` | re-entrancy guard held while a group callback runs |
| `all_reduce` | `fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, ReduceOp, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst, op, deadline) |
| `all_gather` | `fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst, deadline) |
| `reduce_scatter` | `fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, ReduceOp, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst, op, deadline) |
| `broadcast` | `fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, usize, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst, root, deadline) |
| `all_to_all` | `fun(ptr, *Group, *smll.tensor.Tensor, *smll.tensor.Tensor, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst, deadline) |
| `all_to_all_v` | `fun(ptr, *Group, *smll.tensor.Tensor, *usize, *smll.tensor.Tensor, *usize, smll.backend.DType, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, send_counts, dst, recv_counts, dtype, deadline) |
| `send` | `fun(ptr, *Group, *smll.tensor.Tensor, usize, std.chrono.time.Instant) Error` | transport implementation taking (context, group, src, dst_rank, deadline) |
| `recv` | `fun(ptr, *Group, *smll.tensor.Tensor, usize, std.chrono.time.Instant) Error` | transport implementation taking (context, group, dst, src_rank, deadline) |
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
| `op` | reduction operation (sum, mean, min or max) agreed upon by every rank |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### all_gather

```mach
pub fun all_gather(g: *Group, src: *smll.tensor.Tensor, dst: *smll.tensor.Tensor) Error
```

gather src from every rank of g and concatenate into dst in rank order

validates group configuration, guards against re-entrant calls on g, checks faulted without advancing seq, and
computes a checked monotonic deadline from g.timeout_ms before invoking g.all_gather. updates g.last_error to the
returned outcome on deadline failure or callback return. requires dst.count == src.count * g.world with checked
count and byte products, placing rank r's src.count elements at element offset r * src.count; same-buffer src/dst
aliasing is rejected (no in-place gather)

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device, forwarded to transport preflight even when nil; must not alias dst's buffer |
| `dst` | output tensor on g.device with dst.count == src.count * g.world, distinct from src's buffer, forwarded even when nil |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### reduce_scatter

```mach
pub fun reduce_scatter(g: *Group, src: *smll.tensor.Tensor, dst: *smll.tensor.Tensor, op: ReduceOp) Error
```

reduce src across every rank of g and scatter each rank's slice into dst

validates group configuration, guards against re-entrant calls on g, checks faulted without advancing seq, and
computes a checked monotonic deadline from g.timeout_ms before invoking g.reduce_scatter. updates g.last_error to the
returned outcome on deadline failure or callback return. requires src.count == dst.count * g.world with checked
count and byte products, reducing all src.count elements across ranks and writing rank r's shard
[r * dst.count .. (r + 1) * dst.count) into dst; same-buffer src/dst aliasing is rejected (no in-place reduce-scatter)

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device with src.count == dst.count * g.world, forwarded even when nil; must not alias dst's buffer |
| `dst` | output tensor on g.device receiving this rank's reduced shard, distinct from src's buffer, forwarded even when nil |
| `op` | reduction operation (sum, mean, min or max) agreed upon by every rank |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### broadcast

```mach
pub fun broadcast(g: *Group, src: *smll.tensor.Tensor, dst: *smll.tensor.Tensor, root: usize) Error
```

broadcast src from root across every rank of g and write the result into dst

validates group configuration, guards against re-entrant calls on g, checks faulted without advancing seq, and
computes a checked monotonic deadline from g.timeout_ms before invoking g.broadcast. forwards root and nil tensors
unmodified so the transport validates them collectively. updates g.last_error to the returned outcome on deadline
failure or callback return. src is read only on rank == root (non-root ranks ignore src and may pass nil), dst
defines the common dtype and element count on every rank (src.count == dst.count and exact full-dense in-place
allowed on root), and root is part of the collective operation identity agreed upon by every rank

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device read only on rank == root (ignored on non-root ranks, which may pass nil), forwarded unmodified |
| `dst` | output tensor on g.device defining the common dtype and element count on every rank, forwarded even when nil |
| `root` | source rank index forming part of the collective operation identity, forwarded unmodified even when out of range |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### all_to_all

```mach
pub fun all_to_all(g: *Group, src: *smll.tensor.Tensor, dst: *smll.tensor.Tensor) Error
```

exchange equal-sized slices between every pair of ranks in g

validates group configuration, guards against re-entrant calls on g, checks faulted without advancing seq, and
computes a checked monotonic deadline from g.timeout_ms before invoking g.all_to_all. updates g.last_error to the
returned outcome on deadline failure or callback return. a missing callback returns local configuration without
modifying g.seq, g.last_error, or g.faulted. requires src.count == dst.count divisible by g.world with checked
chunk count and byte products, placing chunk d of rank s's src into slot s of rank d's dst; same-buffer src/dst
aliasing is rejected (no in-place all-to-all)

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device, forwarded to transport preflight even when nil; must not alias dst's buffer |
| `dst` | output tensor on g.device with dst.count == src.count divisible by g.world, distinct from src's buffer, forwarded even when nil |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### all_to_all_v

```mach
pub fun all_to_all_v(
    g: *Group,
    src: *smll.tensor.Tensor,
    send_counts: *usize,
    dst: *smll.tensor.Tensor,
    recv_counts: *usize,
    dtype: smll.backend.DType,
) Error
```

exchange variable-sized slices between every pair of ranks in g

validates group configuration, guards against re-entrant calls on g, checks faulted without advancing seq, and
computes a checked monotonic deadline from g.timeout_ms before invoking g.all_to_all_v. forwards src, send_counts,
dst, recv_counts, and dtype unmodified (including nil) so the transport snapshots counts and validates collectively.
updates g.last_error to the returned outcome on deadline failure or callback return. a missing callback returns local
configuration without modifying g.seq, g.last_error, or g.faulted. each rank passes explicit dtype and readable host
count arrays send_counts and recv_counts of length g.world (kept stable for the duration of the call); src input is
packed by destination rank and dst output is packed by source rank, both in increasing rank order (0..g.world). a
side with zero total count must pass nil for its tensor (and non-zero total requires a dense tensor matching the
checked sum and byte product). same-buffer src/dst aliasing is rejected whenever both sides are non-empty (no
in-place all-to-all-v)

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device packed by destination rank (0..g.world) when send_counts sums to non-zero, or nil when zero; forwarded unmodified |
| `send_counts` | pointer to a readable host array of g.world element counts to send to each destination rank, kept stable for the duration of the call; forwarded unmodified |
| `dst` | owned output tensor on g.device packed by source rank (0..g.world) when recv_counts sums to non-zero, or nil when zero; forwarded unmodified |
| `recv_counts` | pointer to a readable host array of g.world element counts to receive from each source rank, kept stable for the duration of the call; forwarded unmodified |
| `dtype` | explicit element representation shared by all ranks and any non-empty src/dst tensors |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### send

```mach
pub fun send(g: *Group, src: *smll.tensor.Tensor, dst_rank: usize) Error
```

send src directly to dst_rank on a per-pair sequence space disjoint from g.seq

validates group configuration, guards against re-entrant calls on g, checks faulted without modifying g.last_error,
validates dst_rank != g.rank and dst_rank \< g.world (updating g.last_error to configuration on invalid peer without
faulting or computing a deadline), computes a checked monotonic deadline from g.timeout_ms, and invokes g.send
forwarding src even when nil

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `src` | input tensor on g.device, forwarded to transport preflight even when nil |
| `dst_rank` | destination rank index in 0..g.world distinct from g.rank |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### recv

```mach
pub fun recv(g: *Group, dst: *smll.tensor.Tensor, src_rank: usize) Error
```

receive into dst directly from src_rank on a per-pair sequence space disjoint from g.seq

validates group configuration, guards against re-entrant calls on g, checks faulted without modifying g.last_error,
validates src_rank != g.rank and src_rank \< g.world (updating g.last_error to configuration on invalid peer without
faulting or computing a deadline), computes a checked monotonic deadline from g.timeout_ms, and invokes g.recv
forwarding dst even when nil

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `dst` | output tensor on g.device backed by owned storage, forwarded to transport preflight even when nil |
| `src_rank` | source rank index in 0..g.world distinct from g.rank |
| **returns** | ok on success, configuration on invalid or re-entrant call, faulted when already faulted, or the transport outcome |

### sync_gradients

```mach
pub fun sync_gradients(g: *Group, model: *smll.nn.Model, backward: *smll.tensor.Tape) Error
```

average trainable parameter gradients across every rank of g using deterministic dtype-grouped buckets

holds g.busy across readiness validation, preflight, device callbacks, nested guarded collectives, and scratch
teardown (so re-entrant calls from callbacks fail with configuration without advancing seq or changing last_error).
manifest gradient dtype always comes from ops.gradient_type(backward, p.value) regardless of presence. present
storage whose dtype disagrees with ops.gradient_type fails coordinated preflight with dtype (peers receive
peer_rejected). runs a seven-collective control sequence (hdr, hdr_ack, broadcast, vote, vote_ack, mask, mask_ack)
before reducing active parameters grouped by gradient dtype in deterministic order in buckets up to 16 MiB
(single-parameter and oversized buckets reduce directly with zero extra allocation or copy, while multi-parameter
buckets pack and unpack on device with zero host copies). backward is compared only by pointer identity against
?model.memory (never dereferenced, nil is safe for cross-tape training via ops.gradient_type). manifest agreement
completes before presence-mask exchange. protocol-level faults (manifest mismatch, unpack failure, or any failure
after at least one bucket has been published) latch g.faulted = 1 while the transport's rendezvous.faulted latches
only on transport-level faults

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread with all_reduce, broadcast, and a usable device |
| `model` | model whose trainable parameters reside on g.device and ?model.memory, nil joins preflight rejection cleanly |
| `backward` | backward tape pointer compared only by identity against ?model.memory, nil for standard cross-tape gradients |
| **returns** | ok on success, configuration/shape/dtype/device/allocation/backend/peer_rejected on rejection, or fatal error |

### step

```mach
pub fun step(g: *Group, o: *smll.optim.Optimizer) StepOutcome
```

run a consensus optimizer step across every rank of g

holds g.busy across readiness checks, scratch setup, local prepare, three all_reduce(max) collectives (r1_vote,
r1_ack, r2_ack), commit, and device sync. requires g.all_reduce and a usable device (g.broadcast may be nil).
preserves g.last_error and g.faulted on layer-0 rejection and latches g.faulted on protocol or post-vote failure

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `o` | initialized optimizer on g.device, nil participates in the vote with abort verdict 2 |
| **returns** | applied, skipped, failed_clean, commit_uncertain, or commit_failed |

### scaled_step

```mach
pub fun scaled_step(g: *Group, o: *smll.optim.Optimizer, s: *smll.optim.Scaler) StepOutcome
```

run a consensus dynamically scaled optimizer step across every rank of g

validates s with optim.scaler_valid before voting; an invalid scaler participates in the vote with abort verdict 2
without mutating s. on consensus skip, clears model gradients and halves s via optim.scaler_update; on consensus
applied with acknowledged commit, advances s via optim.scaler_update; on failed_clean, commit_uncertain, or
commit_failed, leaves s unchanged

| Parameter | |
| :--- | :--- |
| `g` | active group handle owned exclusively by the calling thread at a stable address |
| `o` | initialized optimizer on g.device, nil participates in the vote with abort verdict 2 |
| `s` | dynamic loss scale, nil or invalid participates in the vote with abort verdict 2 without mutation |
| **returns** | applied, skipped, failed_clean, commit_uncertain, or commit_failed |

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

### step_name

```mach
pub fun step_name(o: StepOutcome) *u8
```

static lowercase name of a consensus step outcome

| Parameter | |
| :--- | :--- |
| `o` | step outcome case to name |
| **returns** | case name as declared on StepOutcome |

