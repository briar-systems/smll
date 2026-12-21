[smll](../../README.md) / [backend](../README.md) / **cpu**

# smll.backend.cpu

reference host device. every operation runs over strided rank-four spaces, with packed register-tiled kernels for binary32 and binary64 products
and vector lanes for contiguous binary32 and binary64 rows

HOST runs every command on the calling thread. a device opened through a driver owns a pool of workers and
splits large commands over disjoint ranges of the output space, so each output is computed exactly as on HOST.
host callbacks of unary and binary commands may then run on several threads at once

The directory's root module is [`smll.backend.cpu`](../cpu.md).

| Module | |
| :--- | :--- |
| [`gemm`](gemm.md) | packed, cache-blocked matrix products in binary32 and binary64 |
| [`lanes`](lanes.md) | contiguous rows of binary32 and binary64 elements, several outputs at a time |
| [`pool`](pool.md) | persistent worker threads that share one job at a time with the thread that submits it |

