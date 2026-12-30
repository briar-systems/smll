# Collective communication

[SMLL](../README.md) · [API reference](smll/README.md) · [Examples](examples.md)

`smll.dist` defines the synchronous collective group contract (`Group`, `ReduceOp`, `Error`, `all_reduce`, `dnit`, `faulted`, and `name`) without depending on a specific transport. `smll.dist.rendezvous` provides the built-in in-process host-staged transport for coordinating threads inside one process.

## Creating a rendezvous and joining ranks

1. Allocate a `Rendezvous` at a stable address and initialize it with `rendezvous.init(?rv, ?alloc, world)`. The allocator's `fn_allocate` and `fn_deallocate` must be non-nil, `world` must be positive, `alloc`'s backing state must outlive `rv`, and custom allocator callbacks must not call back into `smll.dist.rendezvous`.
2. Call `rendezvous.join(?rv, ?g, rank, device, timeout_ms)` once per rank. Each `Group` must live at a stable address, belong exclusively to one thread, and be empty/zeroed (or already released by `dist.dnit`); a non-empty `Group` is rejected with `Error.configuration` without modifying it.
3. Each rank index in `0..world` can be claimed at most once over the lifetime of `rv`.
4. Each non-HOST device may be bound to only one active rank at a time; `cpu.HOST` may be shared across ranks, provided each rank uses disjoint `dst` buffers across ranks.
5. `device.transfer` must be non-nil (and `device.synchronize` must be non-nil whenever `device.pending != 0`). `timeout_ms` must be in `1..=dist.MAX_TIMEOUT_MS`.

## Supported operations

`dist.all_reduce(?g, src, dst, op)` is synchronous across all `world` ranks and supports:

- `ReduceOp.sum{}` and `ReduceOp.mean{}` over `single`-precision (`f32`) tensors on `g.device` (set `tape.dtype = B.DType.single{};`, since `tensor.init` defaults to `double`).
- Full dense tensors (including rank-0 scalars and `sever` views) with matching element counts across `src`, `dst`, and every rank. `dst` must be backed by owned storage; borrowed `tensor.bind` or cross-tape `tensor.gradient_view` destinations are rejected with `Error.shape`.
- Exact full-dense in-place reduction (`src` and `dst` each covering the full dense root tensor at offset zero; capacity-class-rounded buffers are allowed). Partial or distinct-buffer mapped overlap returns `Error.alias`.
- Fixed rank-order `f64` accumulation so `-0.0` sign bits and cross-thread results remain deterministic.

All ranks must agree on the collective operation, reduction kind, source/destination dtypes, and element count. Re-entrant calls on the same `Group` fail immediately with `Error.configuration` without disturbing `g.busy`.

## Failure handling

`smll.dist.rendezvous` separates recoverable preflight rejections from fatal errors:

- **Recoverable preflight failure:** Descriptor count and dtype agreement are checked only after every rank passes local preflight. If any rank passes invalid tensors (`configuration`, `shape`, `dtype`, `alias`, `device`) or fails pre-vote device sync, staging allocation, or download (`backend`, `allocation`), that rank receives its local error and healthy peers receive `Error.peer_rejected` (even when tensor counts differ). Every rank advances `seq`, `dst` is left untouched, neither `Group` nor `Rendezvous` is faulted, and subsequent collectives can continue.
- **Fatal failure:** Descriptor or op disagreement (`mismatch`), deadline expiry (`timeout`), peer departure (`peer_lost`), or output upload/drain failure (`backend`) permanently latches `faulted` on the rendezvous and participating groups. The earliest participating rank's deadline governs the generation across rejection, reduction, output writes, and completion drain, so an expired deadline faults with `Error.timeout` even when a rank hit a local rejection or a draining sync succeeded late. Later calls on a faulted group return `Error.faulted` without consuming `seq`.
- **Unusable output after writes begin:** Once reduction completes and the output-write phase begins, any fatal failure skips version publication and marks `dst.store`, `dst.store.root.store`, and every `.severed` view chained off the root as `unloaded` (never `released`). Those tensors must not be read again.

## Teardown

1. Call `dist.dnit(?g)` on every joined group. Leaving detaches the group's device, marks the rendezvous closed to new joins, and wakes any active pending collective with `Error.peer_lost`.
2. Join or stop every worker thread that may touch `rv`.
3. Call `rendezvous.close(?rv)`. It returns `0` while groups remain active or any generation still holds references, and returns `1` once it frees internal buffers and zeroes `rv`.

Because `close` zeroes `rv` without keeping a separate lifetime guard, all worker threads touching `rv` must have exited before the final `close`.

See [demo/dist](../demo/dist/src/main.mach) for a minimal two-rank CPU example.
