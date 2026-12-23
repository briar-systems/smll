[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **conv**

# smll.backend.cpu.conv

convolutions over a pool of threads, and the scalar reference for outputs narrower than a binary64 operand

the three commands are one correlation with its operands exchanged. a Sweep slides taps over a source: the filters
over the image for the output, the output over the image for the filters, and the filters over the output for the
image. a strided image gradient is one sweep for every phase of the stride, since the image positions of a phase
all meet the same taps one output pixel apart. every element is thus gathered whole by the thread that owns it

a sweep packs each strip of its source straight into the micro-panel of a register tile and accumulates in blocks
of fixed depth, in order, as smll.backend.cpu.gemm does. results depend on neither the tiles nor the threads that
compute them. a sweep with fewer maps than a register tile has rows, as every depthwise one, reads its operands in
place a line at a time

a bias joins the sums of the first contraction block before they settle, whichever thread computes them, and the sums of
later blocks are added to that

operands narrower than the sums are widened as they are packed. 16-bit outputs hold their sums in binary32 from the
first contraction block to the last, as gemm does, and are rounded once

Source: [`src/backend/cpu/conv.mach`](../../../../src/backend/cpu/conv.mach)

Uses types from [`smll.backend`](../../backend.md), [`smll.backend.cpu.pool`](pool.md).

| Type | | |
| :--- | :--- | :--- |
| [`Resources`](#resources) | `rec` | threads and working memory convolutions borrow from a device |

| Functions | |
| :--- | :--- |
| [`run`](#run) | run a convolution command, splitting a large one over the threads of a device |
| [`evaluate`](#evaluate) | evaluate output elements of a convolution as Convolution defines them, summing in binary64 and rounding once |

---

## Types

### Resources

```mach
pub rec Resources {
    workers: *smll.backend.cpu.pool.Pool;
    scratch: *u8;
    sums:    ptr;
    room:    usize;
}
```

threads and working memory convolutions borrow from a device

| Field | Type | |
| :--- | :--- | :--- |
| `workers` | `*smll.backend.cpu.pool.Pool` | threads that share large commands, nil to run on the calling thread |
| `scratch` | `*u8` | gemm.SCRATCH bytes aligned to a cache line for every thread, by thread index |
| `sums` | `ptr` | space threads share for the sums of separate contraction blocks or for packed taps, aligned alike |
| `room` | `usize` | bytes of sums, zero for none |

## Functions

### run

```mach
pub fun run(c: *smll.backend.Command, cv: *smll.backend.Convolve, r: *Resources)
```

run a convolution command, splitting a large one over the threads of a device. narrower outputs of binary64 operands
are evaluated by the reference

| Parameter | |
| :--- | :--- |
| `c` | validated convolution command |
| `cv` | convolution target and shape from c.kind.convolve |
| `r` | threads and working memory, used by nothing else until this returns |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, cv: *smll.backend.Convolve, first: usize, last: usize)
```

evaluate output elements of a convolution as Convolution defines them, summing in binary64 and rounding once

| Parameter | |
| :--- | :--- |
| `c` | validated convolution command over any real precisions |
| `cv` | convolution target and shape from c.kind.convolve |
| `first` | first element, counted along the last axis first |
| `last` | one past the last element |

