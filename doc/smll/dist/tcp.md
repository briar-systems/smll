[smll](../README.md) / [dist](README.md) / **tcp**

# smll.dist.tcp

loopback and TCP socket bootstrap and collective transport for smll.dist groups

binds rank 0's pre-bound nonblocking listener via listen / close_listener, coordinates world ranks through
join_listener (rank 0) and join (workers or world == 1), and implements all_reduce, all_gather, reduce_scatter,
and broadcast with fixed-rank-order host-staged reduction while leaving send and recv nil;
bootstrap is unauthenticated and must only bind loopback or a trusted private network
(an unauthenticated connection sending malformed bytes aborts bootstrap)

Source: [`src/dist/tcp.mach`](../../../src/dist/tcp.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.dist`](../dist.md).

| Type | | |
| :--- | :--- | :--- |
| [`Config`](#config) | `rec` | configuration for bootstrapping one rank of a TCP collective group |
| [`Listener`](#listener) | `rec` | pre-bound nonblocking bootstrap listener owned by rank 0 prior to join_listener |

| Functions | |
| :--- | :--- |
| [`listen`](#listen) | bind a nonblocking bootstrap listener at endpoint for rank 0 |
| [`close_listener`](#close_listener) | close a bootstrap listener if active and clear its state idempotently |
| [`join_listener`](#join_listener) | bootstrap rank 0 of a TCP collective group using a pre-bound listener |
| [`join`](#join) | bootstrap one rank of a TCP collective group (or a socketless world == 1 group) |

---

## Types

### Config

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
| `endpoint` | `std.net.ip.Endpoint` | coordinator endpoint to bind or connect to (port 0 permitted only when world == 1) |
| `world` | `usize` | total number of ranks in the group |
| `rank` | `usize` | zero-based rank index within 0..world |
| `timeout_ms` | `u64` | per-call collective deadline budget in 1..=D.MAX_TIMEOUT_MS |
| `startup_timeout_ms` | `u64` | bootstrap deadline budget in milliseconds (0 defaults to timeout_ms) |

### Listener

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

```mach
pub fun close_listener(ln: *Listener)
```

close a bootstrap listener if active and clear its state idempotently

| Parameter | |
| :--- | :--- |
| `ln` | listener record to close, safe when nil or already inactive |

### join_listener

```mach
pub fun join_listener(ln: *Listener, g: *smll.dist.Group, alloc: *std.allocator.Allocator, device: *smll.backend.Device, cfg: Config) smll.dist.Error
```

bootstrap rank 0 of a TCP collective group using a pre-bound listener

| Parameter | |
| :--- | :--- |
| `ln` | active bootstrap listener owned by rank 0 |
| `g` | empty group handle to initialize |
| `alloc` | allocator owning transport state for the lifetime of g |
| `device` | device bound to rank 0 for the lifetime of g |
| `cfg` | bootstrap configuration (world >= 2, rank == 0) |
| **returns** | ok on success, or configuration, mismatch, timeout, peer_lost, backend, or allocation on failure |

### join

```mach
pub fun join(g: *smll.dist.Group, alloc: *std.allocator.Allocator, device: *smll.backend.Device, cfg: Config) smll.dist.Error
```

bootstrap one rank of a TCP collective group (or a socketless world == 1 group)

| Parameter | |
| :--- | :--- |
| `g` | empty group handle to initialize |
| `alloc` | allocator owning transport state for the lifetime of g |
| `device` | device bound to this rank for the lifetime of g |
| `cfg` | bootstrap configuration |
| **returns** | ok on success, or configuration, mismatch, timeout, peer_lost, backend, or allocation on failure |

