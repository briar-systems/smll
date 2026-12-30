# Collective communication

[SMLL](../README.md) · [API reference](smll/README.md) · [Examples](examples.md)

`smll.dist` defines the synchronous collective group contract (`Group`, `ReduceOp`, `Error`, `all_reduce`, `all_gather`, `reduce_scatter`, `broadcast`, `dnit`, `faulted`, and `name`) without depending on a specific transport. `smll.dist.rendezvous` provides the built-in in-process host-staged transport for coordinating threads inside one process.

## Creating a rendezvous and joining ranks

1. Allocate a `Rendezvous` at a stable address and initialize it with `rendezvous.init(?rv, ?alloc, world)`. The allocator's `fn_allocate` and `fn_deallocate` must be non-nil, `world` must be positive, `alloc`'s backing state must outlive `rv`, and custom allocator callbacks must not call back into `smll.dist.rendezvous`. There is no fixed `MAX_WORLD` cap; `rendezvous.init` checks `usize` allocation products only.
2. Call `rendezvous.join(?rv, ?g, rank, device, timeout_ms)` once per rank. Each `Group` must live at a stable address, belong exclusively to one thread, and be empty/zeroed (or already released by `dist.dnit`); a non-empty `Group` is rejected with `Error.configuration` without modifying it.
3. Each rank index in `0..world` can be claimed at most once over the lifetime of `rv`.
4. Each non-HOST device may be bound to only one active rank at a time; `cpu.HOST` may be shared across ranks, provided each rank uses disjoint `dst` buffers across ranks.
5. `device.transfer` must be non-nil (and `device.synchronize` must be non-nil whenever `device.pending != 0`). `timeout_ms` must be in `1..=dist.MAX_TIMEOUT_MS`.

## Supported operations

All four collectives are synchronous across all `world` ranks on `g.device`:

- `dist.all_reduce(?g, src, dst, op)` — reduces `src` across all ranks with `ReduceOp.{sum, mean, min, max}` into `dst` (`src.count == dst.count`).
- `dist.all_gather(?g, src, dst)` — gathers `src` from every rank and concatenates into `dst` in rank order `0..world` (`src.count * world == dst.count`).
- `dist.reduce_scatter(?g, src, dst, op)` — reduces `src` across all ranks with `ReduceOp.{sum, mean, min, max}` and writes rank `r`'s slice into `dst` (`dst.count * world == src.count`).
- `dist.broadcast(?g, src, dst, root)` — copies `root`'s `src` into every rank's `dst` (`src.count == dst.count` on `root`; `dst` defines common dtype and count on all ranks).

Tensors must be full dense (including rank-0 scalars and `sever` views). `dst` must be backed by owned storage; borrowed `tensor.bind` or cross-tape `tensor.gradient_view` destinations are rejected with `Error.shape`. All ranks must agree on the collective operation, reduction kind (or `broadcast` `root`), source/destination dtypes, and per-rank element count. Re-entrant calls on the same `Group` fail immediately with `Error.configuration` without disturbing `g.busy`.

### Collective dtype support and aliasing

| Collective | Accepted dtypes | Unsupported / mixed dtype | Copy semantics | Same-buffer aliasing |
| --- | --- | --- | --- | --- |
| `all_reduce` | `double`, `single`, `half`, `bfloat`, `int32` | `int8`, `uint8`, and mixed `src`/`dst` -> `Error.dtype` | Reduction arithmetic below | Exact full-dense in-place allowed (capacity-class-rounded buffers allowed); partial or distinct-buffer mapped overlap -> `Error.alias` |
| `reduce_scatter` | `double`, `single`, `half`, `bfloat`, `int32` | `int8`, `uint8`, and mixed `src`/`dst` -> `Error.dtype` | Reduction arithmetic below | Always rejected (including `world == 1`) -> `Error.alias`; distinct-buffer mapped overlap -> `Error.alias` |
| `all_gather` | All 7 (`double`, `single`, `half`, `bfloat`, `int32`, `int8`, `uint8`) | Mixed `src`/`dst` -> `Error.dtype` | Raw byte-preserving copy (exact bits, incl. `-0.0` and sNaN payloads) | Always rejected (including `world == 1`) -> `Error.alias`; distinct-buffer mapped overlap -> `Error.alias` |
| `broadcast` | All 7 (`double`, `single`, `half`, `bfloat`, `int32`, `int8`, `uint8`) | Mixed `src`/`dst` on `root` -> `Error.dtype` | Raw byte-preserving copy (exact bits, incl. `-0.0` and sNaN payloads) | `root` allows exact full-dense in-place (capacity-class-rounded buffers allowed); partial or distinct-buffer mapped overlap on `root` -> `Error.alias`; non-root `src` is never inspected |

### Broadcast rules

- The common dtype and element count come from `dst`.
- On non-root ranks (`rank != root`), `src` is never inspected (it may be `nil`, invalid, wrong dtype, wrong shape, wrong device, or aliasing).
- `root` is part of the collective operation identity: disagreement across ranks faults with `Error.mismatch` even if a rank also failed local validation. An agreed out-of-range `root >= world` votes recoverable `Error.configuration` on every rank without faulting.

### Reduction arithmetic contract

Reductions (`all_reduce` and `reduce_scatter`) always accumulate in fixed rank order `0 .. world - 1`:

| Dtype | `sum` / `mean` | `min` / `max` | Canonical NaN bits |
| --- | --- | --- | --- |
| `double` | `f64` seeded from rank 0 (`mean(DBL_MAX, DBL_MAX) = +inf`) | IEEE 754 `minimum` / `maximum` | `0x7ff8000000000000` |
| `single` | `f64` seeded from rank 0, rounded once to `f32` (`mean(FLT_MAX, FLT_MAX) = FLT_MAX`) | IEEE 754 `minimum_f32` / `maximum_f32` | `0x7fc00000` |
| `half` | Exact widen to `f32`, sum/mean in `f32` seeded from rank 0, divide by `world::f32`, round once `::f16` (witness `1.0 + 2^-11 + 2^-11 = 0x3c01`, `mean(49152.0, 49152.0) = 49152.0`, `sum` overflow -> `+/-inf`) | IEEE 754 `minimum_f32` / `maximum_f32` on widened `f32`, rounded `::f16` | `0x7e00` |
| `bfloat` | Exact widen `(u32 << 16):~f32`, sum/mean in `f32` seeded from rank 0, divide by `world::f32`, RNE matching `src/backend.mach:1132-1141` (NaN branch before rounding bias; witness `1.0 + 2^-8 + 2^-8 = 0x3f81`, `mean(BF16_MAX, BF16_MAX) = +inf`) | IEEE 754 `minimum_f32` / `maximum_f32` on widened `f32`, converted to `bfloat` | `0x7fc0` |
| `int32` | `i128` seeded from rank 0; `sum` clamps exact total once to `[INT32_MIN, INT32_MAX]` (never wraps; `INT32_MAX + 1 = INT32_MAX`, `INT32_MIN - 1 = INT32_MIN`, `INT32_MAX + 10 - 20 = INT32_MAX - 10`); `mean` divides unclamped `i128` total by `world::i128` truncating toward zero (`mean(INT32_MAX, INT32_MAX) = INT32_MAX`, `mean(INT32_MIN, INT32_MIN) = INT32_MIN`, `mean(-3, 0) = -1`, `mean(-1, 0) = 0`, `mean(-4, 0, 0) = -1`, `mean(-2, 0, 0) = 0`) | Exact signed `i32` | n/a |

- **Signed zero:** `(-0.0) + (-0.0) = -0.0`, `(-0.0) + (+0.0) = +0.0`, `(+x) + (-x) = +0.0`, and `(-0.0) / world = -0.0`. For `min`/`max`, `-0.0 < +0.0`, and equal finite or `+/-inf` values preserve exact bits.
- **Single rank (`world == 1`):** Follows the same widen/divide/narrow path. Floating `min`/`max` self-apply IEEE `minimum`/`maximum` and canonicalize singleton sNaN inputs to the canonical quiet NaN bits in the table above.

## Row-parallel linear pattern

For a row-parallel linear layer whose input activations and weight columns are sharded across ranks with an optional replicated bias, use a two-round rejection vote so ranks never download a host flag from the device:

1. **Preconditions:** `out` must be non-nil (otherwise return `Error.configuration` locally), and bias presence (`layer.bias != nil`) must match across all ranks.
2. **Preallocate `ack` before Round 1:** When `layer.bias != nil`, allocate a one-element zero `int32` tensor (`ack`) before Round 1. Compute `partial = x_shard @ weight^T` only when all local inputs (and `ack` when biased) are available.
3. **Round 1 (`sum`):** Run in-place `dist.all_reduce(g, partial, partial, ReduceOp.sum{})`. Return immediately on error. If `layer.bias == nil`, publish `@out = partial` and return `ok`.
4. **Add bias once:** Compute `y = ops.add(t, partial, tensor.bind(t, layer.bias.value))`.
5. **Round 2 rejection vote:** Pass `ack` to in-place `dist.all_reduce(g, vote, vote, ReduceOp.sum{})`, substituting `nil` when `y == nil`. Peers receive recoverable `Error.peer_rejected`, while the failing rank maps `Error.configuration` to `Error.backend` without faulting the group. Publish `@out = y` only when Round 2 succeeds.

See [demo/dist/src/main.mach](../demo/dist/src/main.mach) for a complete two-rank CPU example.

## Failure handling

`smll.dist.rendezvous` separates recoverable preflight rejections from fatal errors:

- **Recoverable preflight failure:** Descriptor count and dtype agreement are checked only after every rank passes local preflight. If any rank passes invalid tensors (`configuration`, `shape`, `dtype`, `alias`, `device`), agrees on an out-of-range `broadcast` `root >= world`, or fails pre-vote device sync, staging allocation, or download (`backend`, `allocation`), that rank receives its local error and healthy peers receive `Error.peer_rejected` (even when tensor counts differ). Every rank advances `seq`, `dst` is left untouched, neither `Group` nor `Rendezvous` is faulted, and subsequent collectives can continue.
- **Fatal failure:** Descriptor, op, reduction kind, or `broadcast` `root` disagreement (`mismatch`), deadline expiry (`timeout`), peer departure (`peer_lost`), or output upload/drain failure (`backend`) permanently latches `faulted` on the rendezvous and participating groups. The earliest participating rank's deadline governs the generation across rejection, reduction, output writes, and completion drain, so an expired deadline faults with `Error.timeout` even when a rank hit a local rejection or a draining sync succeeded late. Later calls on a faulted group return `Error.faulted` without consuming `seq`.
- **Unusable output after writes begin:** Once reduction completes and the output-write phase begins, any fatal failure skips version publication and marks `dst.store`, `dst.store.root.store`, and every `.severed` view chained off the root as `unloaded` (never `released`). Those tensors must not be read again.

## Teardown

1. Call `dist.dnit(?g)` on every joined group. Leaving detaches the group's device, marks the rendezvous closed to new joins, and wakes any active pending collective with `Error.peer_lost`.
2. Join or stop every worker thread that may touch `rv`.
3. Call `rendezvous.close(?rv)`. It returns `0` while groups remain active or any generation still holds references, and returns `1` once it frees internal buffers and zeroes `rv`.

Because `close` zeroes `rv` without keeping a separate lifetime guard, all worker threads touching `rv` must have exited before the final `close`.
