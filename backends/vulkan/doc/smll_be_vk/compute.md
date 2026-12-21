[smll_be_vk](README.md) / **compute**

# smll_be_vk.compute

strided device kernels over rank-four output spaces sharing one descriptor layout

every kernel is generic over its arithmetic. real commands run in f32, converting each operand
from its storage on load and rounding to the output storage on store. commands whose operands are
all int32 with integer scales run in i32, wrapping modulo 2^32, so they equal the host's binary64
result truncated on store whenever that result fits in int32. integer division truncates toward
zero, and exp, log, sqrt, sigmoid and tanh reproduce the host's truncated binary64 value exactly.

where the host's result is not an int32 the host conversion is undefined and the kernel differs:
division by zero or of -2^31 by -1 is undefined, log of a non-positive value and sqrt of a negative
value give zero, and exp beyond 21 saturates. int32 operands of real commands, such as casts,
fractional scales or scaled transcendentals, round to f32 above 2^24

Source: [`src/compute.mach`](../../src/compute.mach)

