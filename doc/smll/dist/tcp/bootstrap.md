[smll](../../README.md) / [dist](../README.md) / [tcp](README.md) / **bootstrap**

# smll.dist.tcp.bootstrap

TCP bootstrap listener, coordinator handshake, and worker join state machine for smll.dist.tcp

bootstrap is unauthenticated and must only bind loopback or a trusted private network
(an unauthenticated connection sending malformed bytes aborts bootstrap)

Source: [`src/dist/tcp/bootstrap.mach`](../../../../src/dist/tcp/bootstrap.mach)

Uses types from [`smll.backend`](../../backend.md), [`smll.dist`](../../dist.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | configuration for bootstrapping one rank of a TCP collective group |
| [`Listener`](#listener) | `rec` | pre-bound nonblocking bootstrap listener owned by rank 0 prior to join_listener |

| Functions | |
| :--- | :--- |
| [`listen`](#listen) | bind a nonblocking bootstrap listener at endpoint for rank 0 |
| [`close_listener`](#close_listener) | close a bootstrap listener if active and clear its state idempotently |
| [`join_listener_with`](#join_listener_with) | bootstrap rank 0 of a TCP group using a pre-bound listener and caller-supplied callback binding |
| [`join_with`](#join_with) | bootstrap one rank of a TCP group (or a socketless world == 1 group) with caller-supplied callback binding |

---

## Types

### Config

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec Config {
    endpoint:           std.net.ip.Endpoint;
    world:              usize;
    rank:               usize;
    timeout_ms:         u64;
    startup_timeout_ms: u64;
}
```

configuration for bootstrapping one rank of a TCP collective group

| Field | Type | |
| :--- | :--- | :--- |
| `endpoint` | `std.net.ip.Endpoint` | coordinator endpoint to bind or connect to (ignored by join_listener and when world == 1; non-zero port required by join when world >= 2) |
| `world` | `usize` | total number of ranks in the group |
| `rank` | `usize` | zero-based rank index within 0..world |
| `timeout_ms` | `u64` | per-call collective deadline budget in 1..=D.MAX_TIMEOUT_MS |
| `startup_timeout_ms` | `u64` | bootstrap deadline budget in milliseconds (0 defaults to timeout_ms) |

### Listener

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub rec Listener {
    socket:   std.net.tcp.Listener;
    endpoint: std.net.ip.Endpoint;
    active:   u1;
}
```

pre-bound nonblocking bootstrap listener owned by rank 0 prior to join_listener

| Field | Type | |
| :--- | :--- | :--- |
| `socket` | `std.net.tcp.Listener` | bound TCP listener handle |
| `endpoint` | `std.net.ip.Endpoint` | resolved local endpoint bound by listen |
| `active` | `u1` | one while socket holds an open listener owned by this record |

## Functions

### listen

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun listen(ln: *Listener, endpoint: std.net.ip.Endpoint, bound: *std.net.ip.Endpoint) smll.dist.Error
```

bind a nonblocking bootstrap listener at endpoint for rank 0

| Parameter | |
| :--- | :--- |
| `ln` | destination listener record to populate (must be non-nil and inactive) |
| `endpoint` | address and port to bind (port 0 requests an ephemeral port) |
| `bound` | optional destination receiving the resolved bound endpoint, or nil |
| **returns** | ok on success, configuration on invalid arguments or active ln or bind failure, allocation on exhaustion, or backend on endpoint query failure |

### close_listener

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun close_listener(ln: *Listener)
```

close a bootstrap listener if active and clear its state idempotently

| Parameter | |
| :--- | :--- |
| `ln` | listener record to close, safe when nil or already inactive |

### join_listener_with

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun join_listener_with(
    ln: *Listener,
    g: *smll.dist.Group,
    alloc: *std.allocator.Allocator,
    device: *smll.backend.Device,
    cfg: Config,
    bind: fun(*smll.dist.Group),
) smll.dist.Error
```

bootstrap rank 0 of a TCP group using a pre-bound listener and caller-supplied callback binding

ln is untouched on validation, deadline, or device-attach failure, and is consumed
(cleared and closed on later failure) once all three pass

| Parameter | |
| :--- | :--- |
| `ln` | active bootstrap listener owned by rank 0 |
| `g` | empty group handle to initialize |
| `alloc` | allocator owning transport state for the lifetime of g |
| `device` | device bound to rank 0 for the lifetime of g |
| `cfg` | bootstrap configuration (world >= 2, rank == 0; endpoint is ignored) |
| `bind` | optional callback registering group operations (send and recv are initialized nil until bind attaches them) |
| **returns** | ok on success, or configuration, mismatch, timeout, peer_lost, backend, or allocation on failure |

### join_with

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun join_with(
    g: *smll.dist.Group,
    alloc: *std.allocator.Allocator,
    device: *smll.backend.Device,
    cfg: Config,
    bind: fun(*smll.dist.Group),
) smll.dist.Error
```

bootstrap one rank of a TCP group (or a socketless world == 1 group) with caller-supplied callback binding

| Parameter | |
| :--- | :--- |
| `g` | empty group handle to initialize |
| `alloc` | allocator owning transport state for the lifetime of g |
| `device` | device bound to this rank for the lifetime of g |
| `cfg` | bootstrap configuration (non-zero endpoint port required when world >= 2) |
| `bind` | optional callback registering group operations (send and recv are initialized nil until bind attaches them) |
| **returns** | ok on success, or configuration, mismatch, timeout, peer_lost, backend, or allocation on failure |

