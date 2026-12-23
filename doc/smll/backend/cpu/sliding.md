[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **sliding**

# smll.backend.cpu.sliding

maxima and sums over windows that slide over every channel of an image, and their gradients, in vector lanes

the sums are convolutions of single channels whose filter repeats one tap, as an average over windows is. a window is
its rows by its columns, so a row of windows folds the rows it covers into one line and then that line along itself.
a gradient runs back over the same rows. the gradient of a sum spreads along a line and then over its rows, and that of
a maximum counts what ties in every window and gives each its share

rows of the image pass through scratch in the working precision, with what lies outside the image beside them, so no
loop looks for the border. a row that needs neither is read where it lies. each output is folded, or gathers its
windows, in one order whatever neighbours are computed with it, so neither the split over threads nor the processor
shows in a result

Source: [`src/backend/cpu/sliding.mach`](../../../../src/backend/cpu/sliding.mach)

Uses types from [`smll.backend`](../../backend.md).

| Functions | |
| :--- | :--- |
| [`covers`](#covers) | whether a command belongs here: pooling, and convolutions of single channels whose filter repeats one tap and that add no bias |
| [`work`](#work) | element operations a command performs, the measure for splitting it |
| [`evaluate`](#evaluate) | evaluate one part of the outputs of a command |
| [`reference`](#reference) | evaluate output elements of a pooling command as Convolution defines them, in binary64 with one rounding |

---

## Functions

### covers

```mach
pub fun covers(c: *smll.backend.Command, maximum: u1, back: u1, k: *smll.backend.Convolution) u1
```

whether a command belongs here: pooling, and convolutions of single channels whose filter repeats one tap and that add
no bias

| Parameter | |
| :--- | :--- |
| `c` | validated pooling or convolution command |
| `maximum` | one for pooling, zero for convolution |
| `back` | one for image gradient (pool_max_grad or conv_image), zero for forward output |
| `k` | window geometry from c.kind.pool.shape or c.kind.convolve.shape |
| **returns** | one when evaluate accepts the command |

### work

```mach
pub fun work(k: *smll.backend.Convolution) usize
```

element operations a command performs, the measure for splitting it

| Parameter | |
| :--- | :--- |
| `k` | window geometry of a command covers accepts |
| **returns** | elements read and written |

### evaluate

```mach
pub fun evaluate(c: *smll.backend.Command, maximum: u1, back: u1, k: *smll.backend.Convolution, index: usize, parts: usize, scratch: ptr)
```

evaluate one part of the outputs of a command

parts hold whole rows, or stretches of them where a command has fewer rows than parts

| Parameter | |
| :--- | :--- |
| `c` | command covers accepts |
| `maximum` | one for pooling, zero for convolution |
| `back` | one for image gradient (pool_max_grad or conv_image), zero for forward output |
| `k` | window geometry from c.kind.pool.shape or c.kind.convolve.shape |
| `index` | zero-based part |
| `parts` | parts of the command |
| `scratch` | gemm.SCRATCH bytes private to the caller, aligned to a cache line |

### reference

```mach
pub fun reference(c: *smll.backend.Command, back: u1, k: *smll.backend.Convolution, first: usize, last: usize)
```

evaluate output elements of a pooling command as Convolution defines them, in binary64 with one rounding

| Parameter | |
| :--- | :--- |
| `c` | validated pooling command over any precisions |
| `back` | one for pool_max_grad, zero for pool_max |
| `k` | window geometry from c.kind.pool.shape |
| `first` | first element, counted along the last axis first |
| `last` | one past the last element |

