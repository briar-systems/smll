[smll](../../README.md) / [dist](../README.md) / [tcp](README.md) / **io**

# smll.dist.tcp.io

async runtime state, socket lifecycle, batch I/O driver, and shared test helpers for smll.dist.tcp

Source: [`src/dist/tcp/io.mach`](../../../../src/dist/tcp/io.mach)

Uses types from [`smll.backend`](../../backend.md), [`smll.dist`](../../dist.md).

| Type | | |
| :--- | :--- | :--- |
| [`PeerIo`](#peerio) | `rec` | per-peer socket and reusable header state kept at a fixed address across async operations |
| [`P2PStream`](#p2pstream) | `rec` | per-peer directed TCP stream and reusable 64-byte header state for point-to-point transfers |
| [`TcpState`](#tcpstate) | `rec` | heap-owned transport state backing one joined TCP collective group |

| Functions | |
| :--- | :--- |
| [`apply_nodelay`](#apply_nodelay) | disable Nagle best-effort; macOS can return EINVAL if the peer already sent RST |
| [`close_transient_stream`](#close_transient_stream) | abortively close a transient accepted stream through the async driver, falling back to direct close if unadmitted |
| [`wait_batch`](#wait_batch) | wait for at least one async completion on st, retrying interrupted waits |
| [`wait_one_completion`](#wait_one_completion) | wait for a single async completion on st |
| [`drain_rt_only`](#drain_rt_only) | drain remaining completions from a closing or closed runtime without a driver |
| [`close_and_dnit_rt`](#close_and_dnit_rt) | close, drain, and destroy an async I/O runtime |
| [`drain_shutdown`](#drain_shutdown) | drain all pending driver cancellations and runtime completions during shutdown |
| [`shutdown_net`](#shutdown_net) | close all group sockets, drain and tear down driver and runtime, or quarantine state if non-quiescent |
| [`state_free`](#state_free) | free peer tables and the TcpState allocation once network teardown has quiesced |
| [`state_destroy`](#state_destroy) | shut down network resources, detach the device, and free state when quiesced |
| [`leave`](#leave) | group leave callback destroying the heap-owned TcpState |
| [`state_create`](#state_create) | allocate and initialize a heap-owned TcpState record for one rank, including world == 1 |
| [`net_init`](#net_init) | initialize the async I/O runtime, TCP driver, and dedicated close cancel scope |
| [`peer_arm_io`](#peer_arm_io) | arm one peer slot for a batched header-plus-optional-payload read or write |
| [`submit_peer`](#submit_peer) | submit the next chunk of an armed peer's header or payload I/O operation |
| [`drain_batch_abort`](#drain_batch_abort) | drain all pending collective operations after cancelling a failed batch scope |
| [`handle_batch_completion`](#handle_batch_completion) | process one read or write completion for a peer in an active collective batch |
| [`run_batch`](#run_batch) | run all armed peer I/O operations concurrently under scope, cancelling and draining on first fault |
| [`finish_scope`](#finish_scope) | destroy a cancel scope using dnit_wait when drained cleanly or dnit otherwise |
| [`clamped_reply_deadline`](#clamped_reply_deadline) | compute a best-effort fault-reply deadline clamped to min(deadline, now + FAULT_REPLY_MS) |
| [`peer_begin_fault_drain`](#peer_begin_fault_drain) | begin bounded inbound draining into a peer's pinned 64-byte header buffer after half-close |
| [`peer_step_fault_drain`](#peer_step_fault_drain) | continue a peer's bounded post-shutdown inbound drain until EOF, error, or FAULT_DRAIN_MAX_BYTES |
| [`send_coll_ctrl_best_effort`](#send_coll_ctrl_best_effort) | send a best-effort collective fault control frame to clean peers, half-close write, and drain inbound bounded |
| [`stream_fault_notify_and_drain`](#stream_fault_notify_and_drain) | send an optional fault frame from tx_buf, half-close write, and drain bounded inbound bytes into rx_buf |

---

## Types

### PeerIo

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec PeerIo {
    stream:           std.net.tcp.Stream;
    has_stream:       u1;
    write_clean:      u1;
    acked:            u1;
    write_live:       u1;
    watch_live:       u1;
    msg_len:          usize;
    msg_sent:         usize;
    op_hdr:           *u8;
    op_hdr_len:       usize;
    op_hdr_done:      usize;
    op_pay:           *u8;
    op_pay_len:       usize;
    op_pay_done:      usize;
    op_expected_seq:  u64;
    op_is_write:      u1;
    op_validate_data: u1;
    op_live:          u1;
    op_active:        u1;
    drain_bytes:      usize;
    hdr:              [64]u8;
}
```

per-peer socket and reusable header state kept at a fixed address across async operations

| Field | Type | |
| :--- | :--- | :--- |
| `stream` | `std.net.tcp.Stream` | TCP stream handle owned by the async driver once admitted |
| `has_stream` | `u1` | one while stream owns an unclosed socket handle |
| `write_clean` | `u1` | one while the outbound stream boundary is aligned for a new frame |
| `acked` | `u1` | one after rank 0 finishes sending BOOT_ACK(BOOT_OK) to this worker |
| `write_live` | `u1` | one while an async bootstrap write is in flight on stream |
| `watch_live` | `u1` | one while an async bootstrap readable watch is in flight on stream |
| `msg_len` | `usize` | total byte length of the active bootstrap frame in hdr |
| `msg_sent` | `usize` | bytes of the active bootstrap frame written so far |
| `op_hdr` | `*u8` | header buffer for the active collective I/O operation |
| `op_hdr_len` | `usize` | total byte length of the active collective header |
| `op_hdr_done` | `usize` | header bytes transferred so far in the active collective operation |
| `op_pay` | `*u8` | optional payload buffer for the active collective I/O operation |
| `op_pay_len` | `usize` | total payload byte length of the active collective operation |
| `op_pay_done` | `usize` | payload bytes transferred so far in the active collective operation |
| `op_expected_seq` | `u64` | collective sequence number validated on COLL_DATA header reads |
| `op_is_write` | `u1` | one for outbound collective operations, zero for inbound reads |
| `op_validate_data` | `u1` | one when inbound header completion must pass COLL_DATA validation before reading payload |
| `op_live` | `u1` | one while a collective async read or write is in flight on stream |
| `op_active` | `u1` | one while this peer participates in the current collective I/O batch |
| `drain_bytes` | `usize` | inbound bytes consumed during bounded post-shutdown fault draining |
| `hdr` | `[64]u8` | fixed 64-byte header and fault-drain buffer pinned for async I/O |

### P2PStream

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec P2PStream {
    stream:      std.net.tcp.Stream;
    has_stream:  u1;
    write_clean: u1;
    seq:         u64;
    drain_bytes: usize;
    tx_hdr:      [64]u8;
    rx_hdr:      [64]u8;
}
```

per-peer directed TCP stream and reusable 64-byte header state for point-to-point transfers

| Field | Type | |
| :--- | :--- | :--- |
| `stream` | `std.net.tcp.Stream` | TCP stream handle owned by the async driver once admitted |
| `has_stream` | `u1` | one while stream owns an unclosed socket handle |
| `write_clean` | `u1` | one while the outbound stream boundary is aligned for a new frame |
| `seq` | `u64` | next directed transfer sequence number on this stream |
| `drain_bytes` | `usize` | inbound bytes consumed during bounded post-shutdown fault draining |
| `tx_hdr` | `[64]u8` | fixed 64-byte outbound header buffer pinned for async I/O |
| `rx_hdr` | `[64]u8` | fixed 64-byte inbound header and fault-drain buffer pinned for async I/O |

### TcpState

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec TcpState {
    alloc:                    std.allocator.Allocator;
    device:                   *smll.backend.Device;
    world:                    usize;
    rank:                     usize;
    peer_count:               usize;
    peers:                    *PeerIo;
    peer_ptrs:                **u64;
    p2p_send:                 *P2PStream;
    p2p_recv:                 *P2PStream;
    listener:                 std.net.tcp.Listener;
    has_listener:             u1;
    listener_driver_seen:     u1;
    p2p_listener:             std.net.tcp.Listener;
    has_p2p_listener:         u1;
    p2p_listener_driver_seen: u1;
    has_net:                  u1;
    net_quarantined:          u1;
    attached:                 u1;
    p2p_boot_tx:              [64]u8;
    rt:                       std.io.runtime.Runtime;
    driver:                   std.net.async.Driver;
    close_scope:              std.sync.cancel.Scope;
}
```

heap-owned transport state backing one joined TCP collective group

| Field | Type | |
| :--- | :--- | :--- |
| `alloc` | `std.allocator.Allocator` | allocator owning peers, peer_ptrs, p2p tables, driver tables, and this record |
| `device` | `*smll.backend.Device` | bound device attached for the lifetime of the group |
| `world` | `usize` | total number of ranks in the group |
| `rank` | `usize` | this rank's zero-based index |
| `peer_count` | `usize` | world - 1 on rank 0 (world > 1), 1 on workers, 0 when world == 1 |
| `peers` | `*PeerIo` | fixed array of PeerIo entries (nil when world == 1) |
| `peer_ptrs` | `**u64` | world-sized staging pointer array allocated on rank 0 for collective reductions (nil otherwise) |
| `p2p_send` | `*P2PStream` | world-sized array of outbound directed P2P streams (nil when world == 1; slot rank unused) |
| `p2p_recv` | `*P2PStream` | world-sized array of inbound directed P2P streams (nil when world == 1; slot rank unused) |
| `listener` | `std.net.tcp.Listener` | rank 0's bootstrap listener until closed |
| `has_listener` | `u1` | one while listener owns an unclosed socket handle |
| `listener_driver_seen` | `u1` | one once listener has been passed to submit_accept |
| `p2p_listener` | `std.net.tcp.Listener` | temporary listener used during P2P mesh setup until closed |
| `has_p2p_listener` | `u1` | one while p2p_listener owns an unclosed socket handle |
| `p2p_listener_driver_seen` | `u1` | one once p2p_listener has been passed to submit_accept |
| `has_net` | `u1` | one while rt, driver, and close_scope are initialized |
| `net_quarantined` | `u1` | one when non-quiescent teardown prevented destroying driver/runtime, keeping state and buffers alive |
| `attached` | `u1` | one while device holds an active B.attach reference from this state |
| `p2p_boot_tx` | `[64]u8` | heap-pinned 64-byte scratch buffer for worker MSG_BOOT_P2P_DONE async writes |
| `rt` | `std.io.runtime.Runtime` | async I/O runtime owned by this group |
| `driver` | `std.net.async.Driver` | async TCP driver registered on rt |
| `close_scope` | `std.sync.cancel.Scope` | undeadlined root cancel scope dedicated to socket close operations |

## Functions

### apply_nodelay

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun apply_nodelay(s: std.net.tcp.Stream)
```

disable Nagle best-effort; macOS can return EINVAL if the peer already sent RST

| Parameter | |
| :--- | :--- |
| `s` | TCP stream whose socket receives TCP_NODELAY when valid |

### close_transient_stream

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun close_transient_stream(st: *TcpState, s: *std.net.tcp.Stream)
```

abortively close a transient accepted stream through the async driver, falling back to direct close if unadmitted

| Parameter | |
| :--- | :--- |
| `st` | transport state owning the driver and close_scope |
| `s` | transient stream pointer to close |

### wait_batch

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun wait_batch(st: *TcpState, comps: *std.io.runtime.Completion, cap: usize, out_n: *usize) u1
```

wait for at least one async completion on st, retrying interrupted waits

| Parameter | |
| :--- | :--- |
| `st` | transport state owning the driver and runtime |
| `comps` | caller completion buffer |
| `cap` | maximum number of completions to collect |
| `out_n` | destination receiving the collected completion count on success |
| **returns** | one on collected completions, zero on non-interrupted error or closed runtime |

### wait_one_completion

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun wait_one_completion(st: *TcpState, out: *std.io.runtime.Completion) smll.dist.Error
```

wait for a single async completion on st

| Parameter | |
| :--- | :--- |
| `st` | transport state owning the driver and runtime |
| `out` | destination receiving the single completion |
| **returns** | ok when a completion was collected, or backend on fatal error or closed runtime |

### drain_rt_only

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun drain_rt_only(rt: *std.io.runtime.Runtime) u1
```

drain remaining completions from a closing or closed runtime without a driver

| Parameter | |
| :--- | :--- |
| `rt` | I/O runtime to drain |
| **returns** | one when pending reaches zero cleanly, zero on fatal error or stalled open runtime |

### close_and_dnit_rt

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun close_and_dnit_rt(rt: *std.io.runtime.Runtime) u1
```

close, drain, and destroy an async I/O runtime

| Parameter | |
| :--- | :--- |
| `rt` | I/O runtime to tear down |
| **returns** | one iff drained cleanly, dnit succeeded, and pending reached zero |

### drain_shutdown

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun drain_shutdown(st: *TcpState) u1
```

drain all pending driver cancellations and runtime completions during shutdown

| Parameter | |
| :--- | :--- |
| `st` | transport state being shut down |
| **returns** | one when quiescent, zero on fatal wait error or closed runtime |

### shutdown_net

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun shutdown_net(st: *TcpState) u1
```

close all group sockets, drain and tear down driver and runtime, or quarantine state if non-quiescent

| Parameter | |
| :--- | :--- |
| `st` | transport state to shut down (nil or net-less states succeed immediately) |
| **returns** | one when network resources are completely released, zero if quarantined |

### state_free

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun state_free(st: *TcpState)
```

free peer tables and the TcpState allocation once network teardown has quiesced

| Parameter | |
| :--- | :--- |
| `st` | transport state to deallocate (safe when nil) |

### state_destroy

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun state_destroy(st: *TcpState)
```

shut down network resources, detach the device, and free state when quiesced

| Parameter | |
| :--- | :--- |
| `st` | transport state to destroy (safe when nil) |

### leave

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun leave(ctx: ptr, g: *smll.dist.Group)
```

group leave callback destroying the heap-owned TcpState

| Parameter | |
| :--- | :--- |
| `ctx` | opaque TcpState pointer stored on D.Group |
| `g` | group handle being torn down |

### state_create

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun state_create(
    alloc: *std.allocator.Allocator,
    device: *smll.backend.Device,
    world: usize,
    rank: usize,
    is_coord: u1,
) res[*TcpState, smll.dist.Error]
```

allocate and initialize a heap-owned TcpState record for one rank, including world == 1

| Parameter | |
| :--- | :--- |
| `alloc` | allocator owning state and peer tables |
| `device` | already-attached device bound for the lifetime of the state |
| `world` | total number of ranks in the group |
| `rank` | this rank's zero-based index |
| `is_coord` | one for rank 0 of a multi-rank group, zero otherwise |
| **returns** | initialized state pointer, or allocation on allocator exhaustion |

### net_init

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun net_init(st: *TcpState) smll.dist.Error
```

initialize the async I/O runtime, TCP driver, and dedicated close cancel scope

| Parameter | |
| :--- | :--- |
| `st` | transport state whose network fields are initialized |
| **returns** | ok on success, allocation on resource exhaustion, or backend on runtime/driver/scope error |

### peer_arm_io

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun peer_arm_io(
    p: *PeerIo,
    hdr: *u8,
    hdr_len: usize,
    pay: *u8,
    pay_len: usize,
    is_write: u1,
    validate_data: u1,
    expect_seq: u64,
)
```

arm one peer slot for a batched header-plus-optional-payload read or write

| Parameter | |
| :--- | :--- |
| `p` | peer slot to arm |
| `hdr` | header buffer pointer |
| `hdr_len` | header byte length |
| `pay` | optional payload buffer pointer |
| `pay_len` | payload byte length |
| `is_write` | one for outbound write, zero for inbound read |
| `validate_data` | one to validate COLL_DATA header before starting payload read |
| `expect_seq` | collective sequence number expected in COLL_DATA headers |

### submit_peer

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun submit_peer(st: *TcpState, scope: *std.sync.cancel.Scope, idx: usize) smll.dist.Error
```

submit the next chunk of an armed peer's header or payload I/O operation

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| `scope` | cancel scope governing the operation |
| `idx` | peer index in st.peers |
| **returns** | ok on submission (or already complete), or mapped submit error |

### drain_batch_abort

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun drain_batch_abort(st: *TcpState) u1
```

drain all pending collective operations after cancelling a failed batch scope

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| **returns** | one when drained cleanly, zero on fatal wait error or closed runtime |

### handle_batch_completion

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun handle_batch_completion(
    st: *TcpState,
    scope: *std.sync.cancel.Scope,
    idx: usize,
    c: *std.io.runtime.Completion,
    in_flight: *usize,
    fault_err: *smll.dist.Error,
    has_fault: *u1,
)
```

process one read or write completion for a peer in an active collective batch

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| `scope` | cancel scope governing follow-up chunk submissions |
| `idx` | peer index in st.peers |
| `c` | completion record for this peer |
| `in_flight` | counter incremented when a follow-up chunk is submitted |
| `fault_err` | destination latching the first batch fault error |
| `has_fault` | flag indicating whether a fault has been latched |

### run_batch

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun run_batch(st: *TcpState, scope: *std.sync.cancel.Scope, out_drain_ok: *u1) smll.dist.Error
```

run all armed peer I/O operations concurrently under scope, cancelling and draining on first fault

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| `scope` | cancel scope governing the batch |
| `out_drain_ok` | destination receiving one if completions drained cleanly, zero otherwise |
| **returns** | ok on full batch completion, or the first latched fault error |

### finish_scope

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun finish_scope(scope: *std.sync.cancel.Scope, drain_ok: u1)
```

destroy a cancel scope using dnit_wait when drained cleanly or dnit otherwise

| Parameter | |
| :--- | :--- |
| `scope` | cancel scope to destroy |
| `drain_ok` | one when all operations registered on scope have already drained |

### clamped_reply_deadline

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun clamped_reply_deadline(deadline: std.chrono.time.Instant, out: *std.chrono.time.Instant) u1
```

compute a best-effort fault-reply deadline clamped to min(deadline, now + FAULT_REPLY_MS)

| Parameter | |
| :--- | :--- |
| `deadline` | caller collective deadline |
| `out` | destination receiving the clamped deadline on success |
| **returns** | one if budget remains, zero if deadline expired or clock failed |

### peer_begin_fault_drain

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun peer_begin_fault_drain(st: *TcpState, scope: *std.sync.cancel.Scope, idx: usize) u1
```

begin bounded inbound draining into a peer's pinned 64-byte header buffer after half-close

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| `scope` | cancel scope governing the drain read |
| `idx` | peer index in st.peers |
| **returns** | one if the initial drain read was submitted, zero otherwise |

### peer_step_fault_drain

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun peer_step_fault_drain(st: *TcpState, scope: *std.sync.cancel.Scope, idx: usize, c: *std.io.runtime.Completion) u1
```

continue a peer's bounded post-shutdown inbound drain until EOF, error, or FAULT_DRAIN_MAX_BYTES

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| `scope` | cancel scope governing the drain read |
| `idx` | peer index in st.peers |
| `c` | completed CTX_DRAIN read event |
| **returns** | one if another drain read was submitted, zero when draining ends |

### send_coll_ctrl_best_effort

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun send_coll_ctrl_best_effort(
    st: *TcpState,
    seq: u64,
    msg_type: u8,
    flag: u8,
    err_code: u8,
    deadline: std.chrono.time.Instant,
)
```

send a best-effort collective fault control frame to clean peers, half-close write, and drain inbound bounded

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and peers |
| `seq` | collective sequence number placed in the control frame |
| `msg_type` | collective control message type byte |
| `flag` | control flag byte |
| `err_code` | wire error code byte |
| `deadline` | caller collective deadline bounding the reply and drain scope |

### stream_fault_notify_and_drain

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun stream_fault_notify_and_drain(
    st: *TcpState,
    stream: *std.net.tcp.Stream,
    has_stream: u1,
    write_clean: *u1,
    tx_buf: *u8,
    has_frame: u1,
    frame_len: usize,
    rx_buf: *u8,
    drain_bytes: *usize,
    ctx_idx: usize,
    deadline: std.chrono.time.Instant,
) u1
```

send an optional fault frame from tx_buf, half-close write, and drain bounded inbound bytes into rx_buf

rx_buf must be a heap-pinned buffer of at least 64 bytes

| Parameter | |
| :--- | :--- |
| `st` | transport state owning driver and runtime |
| `stream` | stream handle to notify, half-close, and drain |
| `has_stream` | one while stream owns an unclosed socket handle |
| `write_clean` | flag verified as one on entry and cleared to zero before submitting |
| `tx_buf` | optional heap-pinned outbound frame buffer when has_frame is one |
| `has_frame` | one to write tx_buf[0..frame_len] before half-close, zero to half-close immediately |
| `frame_len` | byte length of the prepared frame in tx_buf (at most 64 when has_frame is one) |
| `rx_buf` | heap-pinned inbound drain buffer of at least 64 bytes |
| `drain_bytes` | counter reset to zero and updated with consumed inbound drain bytes |
| `ctx_idx` | context index encoded into CTX_WRITE, CTX_SHUTDOWN, and CTX_DRAIN completions |
| `deadline` | caller deadline bounding the clamped reply and drain scope |
| **returns** | one when skipped or drained cleanly, zero on fatal wait error |

