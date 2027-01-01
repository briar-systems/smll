[smll](../../README.md) / [dist](../README.md) / **tcp**

# smll.dist.tcp

loopback and TCP socket bootstrap, collective, and directed point-to-point transport for smll.dist groups

binds rank 0's pre-bound nonblocking listener via listen / close_listener, coordinates world ranks through
join_listener (rank 0) and join (workers or world == 1), implements all_reduce, all_gather, reduce_scatter,
and broadcast with fixed-rank-order host-staged reduction, and binds directed per-pair send and recv;
bootstrap is unauthenticated and must only bind loopback or a trusted private network
(an unauthenticated connection sending malformed bytes aborts bootstrap)

The directory's root module is [`smll.dist.tcp`](../tcp.md).

| Module | |
| :--- | :--- |
| [`bootstrap`](bootstrap.md) | TCP bootstrap listener, coordinator handshake, and worker join state machine for smll.dist.tcp |
| [`collective`](collective.md) | host-staged TCP collective execution engine for smll.dist groups |
| [`io`](io.md) | async runtime state, socket lifecycle, batch I/O driver, and shared test helpers for smll.dist.tcp |
| [`p2p`](p2p.md) | directed per-pair TCP point-to-point send and recv transport for smll.dist.tcp |
| [`wire`](wire.md) | wire constants, frame codecs, context packing, and error mappings for smll.dist.tcp |

