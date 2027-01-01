[smll](../../README.md) / [dist](../README.md) / [tcp](README.md) / **p2p**

# smll.dist.tcp.p2p

directed per-pair TCP point-to-point send and recv transport for smll.dist.tcp

executes synchronous byte-preserving transfers over dedicated (src -> dst) streams with per-pair
send_seq/recv_seq counters disjoint from Group.seq, chunked device staging bounded by P2P_CHUNK_BYTES,
strict Stage 1-4 writes_started commit boundaries, and bounded half-close fault draining;
transport is unauthenticated plaintext and must only bind loopback or a trusted private network
(peer link validation assumes single-homed peers with consistent source IPs; full authenticity beyond
trusted private networks requires mTLS/PSK)

Source: [`src/dist/tcp/p2p.mach`](../../../../src/dist/tcp/p2p.mach)

Uses types from [`smll.dist`](../../dist.md).

| Functions | |
| :--- | :--- |
| [`bind`](#bind) | bind directed point-to-point send and recv callbacks on a joined TCP group handle |

---

## Functions

### bind

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun bind(g: *smll.dist.Group)
```

bind directed point-to-point send and recv callbacks on a joined TCP group handle

| Parameter | |
| :--- | :--- |
| `g` | group handle initialized by bootstrap (ignored when nil) |

