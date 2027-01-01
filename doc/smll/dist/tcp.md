[smll](../README.md) / [dist](README.md) / **tcp**

# smll.dist.tcp

loopback and TCP socket bootstrap, collective, and directed point-to-point transport for smll.dist groups

binds rank 0's pre-bound nonblocking listener via listen / close_listener, coordinates world ranks through
join_listener (rank 0) and join (workers or world == 1), implements all_reduce, all_gather, reduce_scatter,
and broadcast with fixed-rank-order host-staged reduction, and binds directed per-pair send and recv;
bootstrap is unauthenticated and must only bind loopback or a trusted private network
(an unauthenticated connection sending malformed bytes aborts bootstrap)

Source: [`src/dist/tcp.mach`](../../../src/dist/tcp.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.dist`](../dist.md), [`smll.dist.tcp.bootstrap`](tcp/bootstrap.md).

| Functions | |
| :--- | :--- |
| [`join_listener`](#join_listener) | bootstrap rank 0 of a TCP collective group using a pre-bound listener |
| [`join`](#join) | bootstrap one rank of a TCP collective group (or a socketless world == 1 group) |

---

## Functions

### join_listener

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun join_listener(ln: *smll.dist.tcp.bootstrap.Listener, g: *smll.dist.Group, alloc: *std.allocator.Allocator, device: *smll.backend.Device, cfg: smll.dist.tcp.bootstrap.Config) smll.dist.Error
```

bootstrap rank 0 of a TCP collective group using a pre-bound listener

ln is untouched on validation, deadline, or device-attach failure, and is consumed
(cleared and closed on later failure) once all three pass

| Parameter | |
| :--- | :--- |
| `ln` | active bootstrap listener owned by rank 0 |
| `g` | empty group handle to initialize |
| `alloc` | allocator owning transport state for the lifetime of g |
| `device` | device bound to rank 0 for the lifetime of g |
| `cfg` | bootstrap configuration (world >= 2, rank == 0; endpoint is ignored) |
| **returns** | ok on success, or configuration, mismatch, timeout, peer_lost, backend, or allocation on failure |

### join

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun join(g: *smll.dist.Group, alloc: *std.allocator.Allocator, device: *smll.backend.Device, cfg: smll.dist.tcp.bootstrap.Config) smll.dist.Error
```

bootstrap one rank of a TCP collective group (or a socketless world == 1 group)

| Parameter | |
| :--- | :--- |
| `g` | empty group handle to initialize |
| `alloc` | allocator owning transport state for the lifetime of g |
| `device` | device bound to this rank for the lifetime of g |
| `cfg` | bootstrap configuration (non-zero endpoint port required when world >= 2) |
| **returns** | ok on success, or configuration, mismatch, timeout, peer_lost, backend, or allocation on failure |

## Forwards

| Name | Kind | From | |
| :--- | :--- | :--- | :--- |
| `Config` | `rec` | [`smll.dist.tcp.bootstrap.Config`](tcp/bootstrap.md#config) | configuration for bootstrapping one rank of a TCP collective group |
| `Listener` | `rec` | [`smll.dist.tcp.bootstrap.Listener`](tcp/bootstrap.md#listener) | pre-bound nonblocking bootstrap listener owned by rank 0 prior to join_listener |
| `listen` | `fun` | [`smll.dist.tcp.bootstrap.listen`](tcp/bootstrap.md#listen) | bind a nonblocking bootstrap listener at endpoint for rank 0 |
| `close_listener` | `fun` | [`smll.dist.tcp.bootstrap.close_listener`](tcp/bootstrap.md#close_listener) | close a bootstrap listener if active and clear its state idempotently |

