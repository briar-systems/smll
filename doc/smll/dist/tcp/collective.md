[smll](../../README.md) / [dist](../README.md) / [tcp](README.md) / **collective**

# smll.dist.tcp.collective

host-staged TCP collective execution engine for smll.dist groups

implements all_reduce, all_gather, reduce_scatter, and broadcast over joined TcpState handles
using four-stage preflight/agreement/chunked-exchange/two-phase-commit coordination while
leaving send and recv untouched

Source: [`src/dist/tcp/collective.mach`](../../../../src/dist/tcp/collective.mach)

Uses types from [`smll.dist`](../../dist.md).

| Functions | |
| :--- | :--- |
| [`bind`](#bind) | bind collective callbacks on a joined TCP group handle while leaving send and recv untouched |

---

## Functions

### bind

Only where `capability.HAS_SOCKETS && capability.HAS_CLOCK && capability.HAS_IO_QUEUE && capability.HAS_PAGES && capability.HAS_THREADS`.

```mach
pub fun bind(g: *smll.dist.Group)
```

bind collective callbacks on a joined TCP group handle while leaving send and recv untouched

| Parameter | |
| :--- | :--- |
| `g` | group handle initialized by bootstrap |

