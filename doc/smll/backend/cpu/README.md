[smll](../../README.md) / [backend](../README.md) / **cpu**

# smll.backend.cpu

reference host device. every operation runs over strided rank-four spaces, with packed register-tiled kernels for products
and typed rows for elementwise work and reductions, in vector lanes where a row is contiguous

HOST runs every command on the calling thread. a device opened through a driver owns a pool of workers and
splits large commands over disjoint ranges of the output space, so each output is computed exactly as on HOST.
host callbacks of unary and binary commands may then run on several threads at once

The directory's root module is [`smll.backend.cpu`](../cpu.md).

| Module | |
| :--- | :--- |
| [`activation`](activation.md) | the exponential, activations and their gradients in vector lanes over any strides |
| [`adam`](adam.md) | fused Adam/AdamW updates and overflow checks over strided rank-four spaces |
| [`affine`](affine.md) | rows of a * b + b', in vector lanes over any strides |
| [`conv`](conv.md) | convolutions over a pool of threads, and the scalar reference for outputs narrower than a binary64 operand |
| [`dot`](dot.md) | sums of products whose outputs share neither operand, such as the dot products of matching rows, in vector lanes over any strides |
| [`dropout`](dropout.md) | host Philox4x32-10 dropout evaluation over logical row-major coordinates |
| [`exponential`](exponential.md) | the exponential in vector lanes, for binary32 and binary64 |
| [`gemm`](gemm.md) | packed, cache-blocked matrix products in binary32 and binary64 |
| [`lanes`](lanes.md) | rows of real elements at any strides, several outputs at a time where a row is contiguous |
| [`narrow`](narrow.md) | 16-bit storage behind kernels that compute in binary32 |
| [`norm`](norm.md) | rows normalized to a root mean square of one, or to a mean of zero and a variance of one, in vector lanes |
| [`packed`](packed.md) | packing weights, and products of dense activation rows with packed ones, decoding each block where it is used |
| [`pool`](pool.md) | persistent worker threads that share one job at a time with the thread that submits it |
| [`rotate`](rotate.md) | paired rotary turns of (u, v) by (cos, sin), in vector lanes over any strides |
| [`rule`](rule.md) | scalar rules of the elementwise operations in binary64, the one definition the reference path and the typed rows share |
| [`sdpa`](sdpa.md) | reference of scaled dot-product attention (sdpa) on the CPU, in binary64 over any strides and precisions |
| [`select`](select.md) | vectorized and reference argmax and topk row selection on the CPU |
| [`sliding`](sliding.md) | maxima and sums over windows that slide over every channel of an image, and their gradients, in vector lanes |
| [`softmax`](softmax.md) | rows of probabilities, their gradient and the sparse cross-entropy built on them, in vector lanes |
| [`stage`](stage.md) | elements of a command between storage and the precision a CPU kernel computes in, a stage at a time |
| [`vector`](vector.md) | what the kernels of a CPU device share about its vector units |

