# Collective and point-to-point communication

[SMLL](../README.md) · [API reference](smll/README.md) · [Examples](examples.md)

`smll.dist` defines the synchronous collective and directed point-to-point group contract (`Group`, `ReduceOp`, `Error`, `StepOutcome`, `all_reduce`, `all_gather`, `reduce_scatter`, `broadcast`, `send`, `recv`, `sync_gradients`, `step`, `scaled_step`, `dnit`, `faulted`, `name`, and `step_name`) without depending on a specific transport. `smll.dist.rendezvous` provides the built-in in-process host-staged transport for coordinating threads inside one process, and `smll.dist.tcp` provides the built-in blocking multi-process TCP collective transport (`send` and `recv` stay `nil` and return `Error.configuration` until TCP point-to-point lands). Shared internal transport helpers live in `smll.dist.common`.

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

In addition, two synchronous directed point-to-point operations transfer raw bytes between two distinct ranks without advancing `Group.seq`:

- `dist.send(?g, src, dst_rank)` — sends full-dense `src` on `g.device` (including rank-0 scalars, `tensor.bind`, and `tensor.sever` views) to `dst_rank`.
- `dist.recv(?g, dst, src_rank)` — receives into full-dense owned-storage `dst` on `g.device` (`tensor.bind` and `tensor.gradient_view` destinations are rejected with `Error.shape`) from `src_rank`.

Tensors must be full dense (including rank-0 scalars and `sever` views). `dst` must be backed by owned storage; borrowed `tensor.bind` or cross-tape `tensor.gradient_view` destinations are rejected with `Error.shape`. All ranks must agree on the collective operation, reduction kind (or `broadcast` `root`), source/destination dtypes, and per-rank element count. Re-entrant calls on the same `Group` fail immediately with `Error.configuration` without disturbing `g.busy`.

### Directed point-to-point transfers (`send` / `recv`)

- **Directed sequence spaces:** Each ordered pair `(src_rank, dst_rank)` maintains its own independent sequence counter (`send_seq`, `recv_seq`, `next_seq`), disjoint from `Group.seq`, so point-to-point transfers can interleave freely with in-progress collectives on other ranks. `send(0 -> 1)` matches only `recv(1 <- 0)` on the same pair sequence; opposite-direction same-opcode pairs (`send`/`send` or `recv`/`recv`) do not match.
- **Peer validation:** `dist.send` and `dist.recv` reject `peer >= g.world` or `peer == g.rank` before computing a deadline, updating `g.last_error` to `Error.configuration` on a healthy group without faulting or invoking transport callbacks (and returning `Error.faulted` without overwriting `g.last_error` on a faulted group).
- **Raw byte-preserving transfer and chunking:** All 7 backend dtypes (`double`, `single`, `half`, `bfloat`, `int32`, `int8`, `uint8`) are copied bit-for-bit (preserving `-0.0` and sNaN payloads) in chunks of at most `rendezvous.P2P_CHUNK_BYTES` (65536 bytes). Transfers record zero autograd edges and leave `src.store.version` untouched.
- **Pool and on-demand counters:** `rendezvous.init` allocates a `world`-sized in-flight pool (`nil` when `world == 1`). Directed pair counters live in an open-addressed hash table allocated and grown on demand under `r.lock`, keeping memory zero when point-to-point is unused.
- **Receiver scratch and synchronized preflight OOM:** The receiver allocates the single host staging buffer (`recv_scratch`) under `r.lock` during preflight only when local checks pass and the sender has not already failed preflight. Local failures (including `nil` tensors, wrong device, borrowed `dst`, producer `sync` failure, receiver scratch OOM, or single-side counter allocation failure) vote recoverably: the failing endpoint gets its local error, the healthy peer gets `Error.peer_rejected`, the pair counter advances by one, `dst` stays untouched, and neither group faults. If both endpoints fail counter allocation before a counter exists, both fault with `Error.allocation`.
- **Deadlines, handoff gap, and upload cleanup drain:** The earliest deadline across the two endpoints governs the transfer across preflight, streaming download, the streaming-to-upload handoff, chunked upload, and draining `sync`. If the handoff check fails before the first upload chunk begins (deadline expired, cross-fault, close, or incomplete staging), `dst` and its severed views remain untouched and usable. Once the first upload chunk starts, any failure skips version publication, marks `dst.store`, its root, and every `.severed` view `unloaded`, and — when no normal drain was attempted and `g.device.pending != 0` — runs one best-effort cleanup `sync` outside `r.lock` while still holding the transfer reference (discarding the cleanup status so the original fault error is preserved).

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

## Gradient synchronization

- **Signature, `backward` context, and re-entrancy:** `dist.sync_gradients(?g, ?model, backward)` runs after local backward and accumulation finish. `backward` is compared only by pointer identity against `?model.memory` (never dereferenced) and passed straight to `ops.gradient_type`: pass the step tape (`?step_tape`) or `nil` for standard cross-tape `tensor.bind` training (`backend.accumulation(model.memory.dtype)`), or `?model.memory` for same-tape backward (preserving `half`/`bfloat` or narrow autocast precision). `g.busy` remains held across readiness validation, preflight, device callbacks, nested guarded collectives, and scratch teardown (`tensor.dnit`), so re-entrant calls from device callbacks fail immediately with `Error.configuration` without advancing `seq` or modifying `last_error`.
- **Ordered manifest agreement before presence mask:** Walks `model.first` in registration order, skipping non-trainable parameters (`nn.buffer` and frozen parameters). Manifest `grad_dtype` always comes from `ops.gradient_type(backward, p.value)` regardless of presence; present storage with a different dtype (for example, reused `half` owner storage when `backward` expects `single`) fails coordinated preflight with `Error.dtype` (peers receive `Error.peer_rejected`). Before exchanging gradients, all ranks run the seven-collective control sequence: (+1) `all_reduce(max)` on `[manifest_bytes, -manifest_bytes]` (`hdr`, bounded to `0x7fffffff` bytes), (+2) `all_reduce(max)` status ack (`hdr_ack`), (+3) `broadcast(root = 0)` of the LE64-framed manifest `(trainable_count, [name_len, name_bytes, rank, dims[0..rank], grad_dtype]*)` (integer fields LE64, `grad_dtype` as a 1-byte dtype tag), (+4) `all_reduce(max)` on the byte-exact comparison vote (`vote`), (+5) `all_reduce(max)` status ack (`vote_ack`), (+6) `all_reduce(max)` on the presence mask (`mask`), and (+7) `all_reduce(max)` status ack (`mask_ack`). Manifest length mismatch stops at +2 and content mismatch stops at +5, latching fatal `Error.mismatch` on every participating `Group` before touching any gradient or entering the presence mask. Empty, all-frozen, or buffer-only models (`trainable_count == 0`) return `Error.ok` at +5 without exchanging a presence mask. Per-parameter mean reductions start at +8.
- **Presence mask and `(any, local)` rules:** Active trainable parameters are synchronized in registration order with `ReduceOp.mean`, so a gradient present on only 1 of `world` ranks is divided by `world` (not contributor count) on every rank:
  - `(0, 0)` (globally absent): untouched — `tensor.gradient(p.value)` stays `nil` (even if `p.value.store.grad` holds an old stale allocation after `optim.zero_grad`), so `optim` skips slot updates, step bumps, and weight decay.
  - `(1, 0)` (absent locally, present on a peer): reuses a stale exclusive `store.grad` when it passes `can_reuse_stale_grad` (same tape, device, `ops.gradient_type` dtype, and shape; dense; live; owned/unborrowed; distinct from the parameter buffer; sufficient byte capacity), or allocates a fresh `tensor.blank_as` tensor (resetting `model.memory.failure` on recoverable OOM so the model tape is never permanently poisoned), zeroes it with `kernel.fill(dst, 0.0)`, reduces with `ReduceOp.mean`, and on `ok` calls `tensor.persist` (for fresh allocations), sets `store.exclusive = 1`, and publishes `store.pass = model.memory.pass`.
  - `(1, 1)` (present locally): reduces in place when `store.exclusive == 1`, or out-of-place into a freshly allocated exclusive buffer when `store.exclusive == 0` (leaving recorded-graph gradients untouched).
- **Version accounting:** Only the gradient tensor's `store.version` bumps once (performed by `all_reduce`; `sync_gradients` adds no extra bump). `p.value.store.version` is never bumped, keeping `optim.current` master weights intact.
- **Local norm clipping:** Because every rank holds the identical averaged replica gradient after `sync_gradients`, `optim.Clip.norm` runs locally without summing squared norms across ranks (no `sqrt(world)` double-counting).
- **Failure semantics (`dist.faulted` vs `rendezvous.faulted`):** Single-rank preflight errors (including `model == nil`, wrong device, unloaded or invalid tensors, incompatible present gradient dtype, `manifest_t` read errors on `rank != 0`, `vote_t` unpack errors, and any prep failure before the first published parameter, `published_any == 0`) enter scheduled collectives with `nil` so peers receive recoverable `Error.peer_rejected` without deadlocking or faulting. Host read failures on `hdr_t`, `vote_t`, or `mask_t` enter the following `hdr_ack`, `vote_ack`, or `mask_ack` collective with `nil` (while healthy peers pass the pre-zeroed/valid `vote_t`), returning `Error.backend` on the failing rank and recoverable `Error.peer_rejected` on healthy peers without faulting, hanging, branching to success, or mutating gradients. Protocol-level faults — manifest disagreement (`Error.mismatch`) and any failure after at least one parameter has already been published (whether transport-fatal or recoverable) — latch `g.faulted = 1` on every participating `Group` so callers abort instead of stepping on mixed averaged and local gradients; `rendezvous.faulted` latches only on transport-level faults.

## Consensus optimizer stepping

- **API and layering:** `dist.step(?g, ?opt)` and `dist.scaled_step(?g, ?opt, ?scaler)` return `dist.StepOutcome` (`failed_clean`, `skipped`, `applied`, `commit_uncertain`, `commit_failed`), and `dist.step_name(outcome)` returns the lowercase variant name. Stepping delegates directly to `optim.{prepare,commit,discard}` and `optim.{scaler_valid,scaler_update}`, keeping `src/dist/` strictly above `smll.optim` with zero reverse imports.
- **Pre-vote validation and scratch setup:** Only `g.all_reduce` (plus a usable device with non-nil `dispatch`, `supports`, `allocate`, `release`, `transfer`, and `synchronize` when `pending != 0`) is required; `g.broadcast` may be `nil`. Four disjoint `[1]i32` scratch tensors — `out_t`, `zero_t` (`0`), `one_t` (`1`), and `two_t` (`2`), allocating `out_t` first — are created and unpacked on a temporary tape before Round 1. When scratch setup succeeds, `optim.scaler_valid(s)` (in `scaled_step`), `o != nil`, `o.model != nil`, device match (`o.memory.device == g.device` and `o.model.memory.device == g.device`), and `optim.prepare(o, ?plan)` run before Round 1, mapping `ready` to `0`, `skipped` to `1`, and invalid or `failed` to abort verdict `2`. Zero `T.unpack` calls occur after `optim.commit` / `B.sync` (or before `r1_ack`).
- **Three-collective `ReduceOp.max` protocol:**
  1. `r1_vote` (+1): `all_reduce(vote_src, out_t, ReduceOp.max{})` over `{0: ready, 1: skipped, 2: failed}` (passing `nil, nil` on scratch failure so peers receive `Error.peer_rejected`), then read `global_verdict` from `out_t`.
  2. `r1_ack` (+2): `all_reduce(zero_t, out_t, ReduceOp.max{})` (passing `nil, nil` if the Round 1 host read failed) so every rank acknowledges the read before any rank branches, discards, commits, clears gradients, or updates `Scaler`.
  3. Monotonicity check: require `local_verdict <= global_verdict <= 2`; any violation latches `g.faulted = 1`, records `Error.backend`, and returns `commit_uncertain`.
  4. Commit and `r2_ack` (+3): on `global_verdict == 0`, run `optim.commit(o, ?plan)` and `B.sync(g.device)`, then run `all_reduce(zero_t, out_t, ReduceOp.max{})` (passing `nil, nil` with local `Error.backend` if commit or sync failed), with zero post-Round-2 host readback.
- **Full-duration `g.busy` guard:** `g.busy` is acquired with `atomic.cas_u32` on entry and held across readiness validation, scratch allocation and unpack, preflight, `optim.prepare`, nested guarded `all_reduce` collectives, `optim.commit`, `B.sync`, `optim.discard`, and LIFO `T.dnit(?scratch)` teardown (exiting in reverse order: `optim.discard` if active, `T.dnit(?scratch)`, then `g.busy = 0`). Re-entrant calls return `failed_clean` immediately without touching `g.busy`, `g.seq`, or `g.last_error`.

| Case / outcome | `g.seq` delta | `o.bound` / `Scaler` / weights | `g.faulted` / `rv.faulted` | `g.last_error` |
| --- | --- | --- | --- | --- |
| Layer-0 invalid or busy `g` (`failed_clean`) | `0` | Unchanged | Unchanged (`0` if healthy) / unchanged | Preserved |
| Layer-0 `g.faulted != 0` (`commit_uncertain`) | `0` | Unchanged | `1` / unchanged | Preserved |
| Agreed abort, `global_verdict == 2` (`failed_clean`) | `+2` | Unchanged (active `plan` discarded; grads untouched) | `0` / `0` | `ok` |
| Consensus skip, `global_verdict == 1` (`skipped`) | `+2` | `o.bound` and weights unchanged (active `plan` discarded); `scaled_step` clears grads (`zero_grad`) and halves `Scaler` (floor `1.0`) | `0` / `0` | `ok` |
| Scratch fail, dropped `r1_vote`, `r1_read` fail, dropped `r1_ack`, or monotonicity violation (`commit_uncertain`) | `+1` (`0` on `r1_vote` fault) or `+2` (`+1` on `r1_ack` fault) | Unchanged (active `plan` discarded; commit never ran) | `1` / transport faults only | Resolved error (`backend` on local read or monotonicity fail) |
| Mid-commit fail, `B.sync` fail, or dropped `r2_ack` (`commit_failed`) | `+3` (`+2` on `r2_ack` fault) | Commit invoked (on mid-commit write failure: `o.bound = 0.0`, `version`/`left = FOREIGN`, and `p.value.store.version` bumps on potentially partial writes; already committed on `B.sync`/`r2_ack` fail); `Scaler` unchanged | `1` / transport faults only | Resolved error (`backend` on local commit/sync fail) |
| Completed `r2_ack` (`applied`) | `+3` | Weights, slots, `o.steps`, and `o.bound` updated (`o.bound = 0.0` if `bound * bound >= room`); `scaled_step` advances `Scaler` only after Round 2 `ok` | `0` / `0` | `ok` |

## Failure handling

`smll.dist.rendezvous` separates recoverable preflight rejections from fatal errors:

- **Recoverable preflight failure:** Descriptor count and dtype agreement are checked only after all participating ranks pass local preflight. If any rank passes invalid tensors (`configuration`, `shape`, `dtype`, `alias`, `device`), agrees on an out-of-range `broadcast` `root >= world`, or fails pre-vote device sync, staging allocation, or download (`backend`, `allocation`), that rank receives its local error and healthy peers receive `Error.peer_rejected` (even when tensor counts differ). Every participating rank advances its collective or pair sequence, `dst` is left untouched, neither `Group` nor `Rendezvous` is faulted, and subsequent operations can continue.
- **Fatal failure and two-way cross-faulting:** Descriptor, op, reduction kind, or `broadcast` `root` disagreement (`mismatch`), deadline expiry (`timeout`), peer departure (`peer_lost`), or transfer/upload/drain failure (`backend`) permanently latches `faulted` on the rendezvous and participating groups. Faulting a collective or a point-to-point transfer cross-faults every other active pending collective generation and point-to-point transfer with `Error.faulted` (or `Error.peer_lost` on departure/close) without mutating already-settled `OUTCOME_OK`/`OUTCOME_REJECTED` slots; unrelated late callers also see `Error.faulted` rather than another operation's `mismatch`. The earliest participating rank's deadline governs each operation across rejection, compute/streaming, output writes, and completion drain, so an expired deadline faults with `Error.timeout` even when a rank hit a local rejection or a draining sync succeeded late. Later calls on a faulted group return `Error.faulted` without consuming `seq` or pair counters.
- **Unusable output after writes begin:** Once output writes begin on a collective or point-to-point destination, any fatal failure skips version publication and marks `dst.store`, `dst.store.root.store`, and every `.severed` view chained off the root as `unloaded` (never `released`). Those tensors must not be read again.

## Multi-process TCP transport (`smll.dist.tcp`)

`smll.dist.tcp` coordinates ranks across processes (or loopback threads) over TCP sockets while keeping the `smll.dist` public API synchronous and blocking. It is guarded at compile time by `std.system.capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`. Internally, `smll.dist.tcp` is organized into `wire`, `io`, `bootstrap`, and `collective` submodules under `src/dist/tcp/`, keeping `src/dist/tcp.mach` as a thin public facade.

### Bootstrap API and ephemeral ports

- `Config` specifies `endpoint` (ignored by `join_listener` and when `world == 1`, where port `0` is permitted; `join` requires a non-zero port when `world >= 2`), `world`, `rank`, `timeout_ms` (`1..=dist.MAX_TIMEOUT_MS`), and `startup_timeout_ms` (`0..=dist.MAX_TIMEOUT_MS`, where `0` defaults to `timeout_ms`).
- `listen(?ln, endpoint, bound)` binds a nonblocking bootstrap `Listener` for rank 0. Port `0` requests an ephemeral port, and `bound` may be `nil` or receive the resolved bound `std.net.ip.Endpoint`.
- `close_listener(?ln)` closes an active `Listener` and clears its state idempotently (safe when `nil` or already inactive).
- `join_listener(?ln, ?g, ?alloc, device, cfg)` bootstraps rank 0 for `world >= 2` (`rank == 0`) using a pre-bound `Listener` (`cfg.endpoint` is ignored). It leaves `ln` untouched on validation, deadline, or `B.attach(device)` failure, and consumes `ln` (clearing it, and closing the socket on later failure) once those checks pass.
- `join(?g, ?alloc, device, cfg)` bootstraps workers, single-rank groups (`world == 1`, where `cfg.endpoint` is ignored and port `0` is permitted), or rank 0 on a fixed non-zero port (port `0` is rejected when `world >= 2`; use `listen` + `join_listener` for ephemeral ports).
- When `world == 1`, `join` opens zero sockets and skips `io_runtime.Runtime` and `net_async.Driver` initialization.
- Workers retry `ECONNREFUSED` (`io_error.REFUSED`) with bounded exponential backoff (`10 ms` initial, doubling up to `100 ms`) up to `startup_timeout_ms`.
- Duplicate or invalid ranks, `world` or protocol mismatches, or early disconnect of an already-acked worker abort bootstrap fail-fast across waiting ranks.
- Bootstrap is unauthenticated and intended only for loopback or a trusted private network (any single unauthenticated peer sending malformed bytes aborts bootstrap).
- `g.send` and `g.recv` remain `nil` until TCP point-to-point lands, so `dist.send` and `dist.recv` return `Error.configuration` without faulting the group.

### Topology, deadlines, and async-backed I/O

- Communication uses a star topology (`rank 0 <-> rank r`). Reductions accumulate in fixed rank order `0..world-1`, producing bit-for-bit identical results to `smll.dist.rendezvous` via shared `smll.dist.common` helpers and the same dtype matrix: 5 arithmetic dtypes (`double`, `single`, `half`, `bfloat`, `int32`) for `all_reduce` and `reduce_scatter`, and all 7 dtypes raw byte-preserving for `all_gather` and `broadcast`.
- `broadcast` with `root != 0` relays `root`'s payload through rank 0 to every other worker and sends a 0-byte `COLL_DATA` confirmation header back to `root`.
- The public API stays 100% blocking with zero public async handles. Internally, the transport drives nonblocking sockets through `std.net.async.Driver`, `std.io.runtime.Runtime`, and `std.sync.cancel.Scope` under a single local monotonic deadline covering accept, connect, read, and write.
- `TCP_NODELAY` is applied best-effort on connected sockets, and `SIGPIPE` is suppressed by `std` (`MSG_NOSIGNAL` on Linux, `SO_NOSIGPIPE` on Darwin; Windows does not raise `SIGPIPE`).

### Wire framing and `writes_started` boundary

- Every collective frame uses a fixed little-endian binary envelope beginning with magic `'SMLT'`, version `1`, message type, flag byte, and `seq` (bootstrap frames carry `world` at bytes 8..15 instead of `seq`). Decoders require zero reserved bytes, closed-set enum and flag values, strict fault error-code whitelists (`DEC_FAULT` / `ACK_FAULT`: `mismatch`, `timeout`, `peer_lost`, `backend`, `allocation`; `COLL_ACK_UP(0)`: `timeout`, `backend` only), `seq == g.seq` on collective frames, and `payload_bytes == expected_bytes` on `COLL_DATA` before reading payload bytes.
- On best-effort fault replies (both bootstrap and collective), the sender writes the fault frame, half-closes writes (`submit_shutdown_write`), and briefly drains bounded unread inbound bytes (up to 64 KiB within `min(now + 50 ms, caller_deadline)`) before closing abortively so TCP does not emit an `RST` that wipes the fault frame.
- Stage 1 pre-allocates all staging buffers before sending or awaiting `COLL_HELLO` (`result_buf` and, on rank 0 for reductions, `chunk_pool`; on workers, `local_buf`), so local OOM votes recoverably (`Error.allocation` on the failing rank and `Error.peer_rejected` on healthy peers).
- **Before writes begin (`writes_started == 0`):** truncation, EOF, framing errors, mismatches, and timeouts latch `g.faulted = 1`, close all sockets immediately, and leave `dst` untouched (`unloaded == 0`, `version` unchanged).
- **After writes begin (`writes_started == 1`):** upload or `B.sync` failures, timeouts, rank 0 `COLL_ACK_UP` failures, and lost, malformed, or faulted `COLL_ACK_DOWN` frames skip the version bump, run one best-effort cleanup `B.sync` when `device.pending != 0` and no drain ran yet, mark `dst.store`, `dst.store.root.store`, and every `.severed` view `unloaded = 1`, latch `g.faulted = 1`, close all sockets immediately, and return a fatal error (never `ok` or `peer_rejected`).

### Asymmetric final-ACK split and process abort rule

Collectives conclude with two acknowledgments after upload and `B.sync`: `COLL_ACK_UP(seq, write_ok)` (worker to rank 0) and `COLL_ACK_DOWN(seq, ACK_COMMIT_OK | ACK_FAULT)` (rank 0 to workers).

- On an asymmetric `r2_ack` split in `dist.step` or `dist.scaled_step`, `StepOutcome.applied` on rank 0 means every peer completed commit and sent `COLL_ACK_UP`, not that rank 0 verified peer receipt of `COLL_ACK_DOWN`. Any worker that loses `COLL_ACK_DOWN` fails closed (`commit_failed`, `dst` unusable where applicable, `g.faulted = 1`, sockets closed) and must exit non-zero.
- On an asymmetric `r1_ack` split on the commit path (`global_verdict == 0`), the uncertain rank returns `commit_uncertain` without committing and closes its sockets, and peers fail `r2_ack` with `commit_failed` (no rank returns `applied`).
- **Process abort rule:** Any rank observing `g.faulted != 0` must abort immediately — never step again, never publish a checkpoint, call `dist.dnit(?g)` to tear down sockets, and exit non-zero.
- **Preventing partial-cluster checkpoints:**
  - *Replicated checkpoint (rank 0 writes full checkpoint):* run one post-step `all_reduce` / barrier before writing.
  - *Sharded / per-rank checkpoints (two-phase stage + single atomic manifest commit):* healthy `applied` ranks durably write unpublished staging shards (`step_K/rank_r.ckpt.tmp`), run an `all_reduce(max)` staging vote (`0 = staged_ok`, `1 = failed`), and only rank 0 atomically publishes the manifest when the vote returns `ok` with `global == 0`. Once rank 0 publishes the manifest, every shard is already durable on disk even if a worker loses the final `COLL_ACK_DOWN` ACK and exits non-zero.

### TCP teardown

`dist.dnit(?g)` closes all driver-owned sockets via `submit_stream_close` (`lifecycle.ABORTIVE`) and `submit_listener_close` (with a post-`dnit` fallback for handles the driver never admitted), drains cancellations and completions until `awaiting_cancellations == 0 && pending == 0` (safe on Windows IOCP), runs `cancel.dnit_wait` on `close_scope`, destroys `Driver` and `Runtime` (`net_async.dnit` and `io_runtime.dnit`), detaches `device`, and frees internal buffers. If a fatal `wait` error or refused `dnit` prevents quiescence, runtime teardown fails closed — cancelling and non-blockingly calling `cancel.dnit` on `close_scope`, setting `net_quarantined`, and quarantining live state, handles, and borrowed buffers instead of closing driver-tracked sockets directly or freeing borrowed memory.

## Teardown

1. Call `dist.dnit(?g)` on every joined group. Leaving detaches the group's device, marks the rendezvous closed to new joins, and wakes all active pending collectives and point-to-point transfers with `Error.peer_lost`.
2. Join or stop every worker thread that may touch `rv`.
3. Call `rendezvous.close(?rv)`. It returns `0` while groups remain active or any collective generation or point-to-point transfer still holds references (including during a post-failure cleanup drain), and returns `1` once it frees internal buffers (including `p2p_pool` and `p2p_counters`) and zeroes `rv`.

Because `close` zeroes `rv` without keeping a separate lifetime guard, all worker threads touching `rv` must have exited before the final `close`.
