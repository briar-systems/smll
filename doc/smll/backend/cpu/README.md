[smll](../../README.md) / [backend](../README.md) / **cpu**

# smll.backend.cpu

reference host device. every operation runs over strided rank-four spaces, with packed register-tiled kernels for binary32 and binary64 products
and typed rows for binary32 and binary64 elementwise work and reductions, in vector lanes where a row is contiguous

HOST runs every command on the calling thread. a device opened through a driver owns a pool of workers and
splits large commands over disjoint ranges of the output space, so each output is computed exactly as on HOST.
host callbacks of unary and binary commands may then run on several threads at once

The directory's root module is [`smll.backend.cpu`](../cpu.md).

| Module | |
| :--- | :--- |
| [`conv`](conv.md) | convolutions in binary32 and binary64 over a pool of threads, and the scalar reference for every other precision |
| [`gemm`](gemm.md) | packed, cache-blocked matrix products in binary32 and binary64 |
| [`lanes`](lanes.md) | rows of binary32 and binary64 elements at any strides, several outputs at a time where a row is contiguous |
| [`packed`](packed.md) | packing weights, and products of dense activation rows with packed ones, decoding each block where it is used |
| [`pool`](pool.md) | persistent worker threads that share one job at a time with the thread that submits it |
| [`rule`](rule.md) | scalar rules of the elementwise operations in binary64, the one definition the reference path and the typed rows share |

