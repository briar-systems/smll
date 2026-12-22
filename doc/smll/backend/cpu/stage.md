[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **stage**

# smll.backend.cpu.stage

elements of a command between storage and the precision a CPU kernel computes in, a stage at a time

Source: [`src/backend/cpu/stage.mach`](../../../../src/backend/cpu/stage.mach)

Uses types from [`smll.backend`](../../backend.md).

| Type | | |
| :--- | :--- | :--- |
| [`Row`](#row) | `rec` | where the operands of one row begin |

| Functions | |
| :--- | :--- |
| [`place`](#place) | the row of a command at one coordinate of its first three axes |
| [`gather`](#gather) | read elements of any storage no wider than the working precision |
| [`spread`](#spread) | write elements of the working precision into the storage of an output, rounding each once |
| [`native`](#native) | whether storage holds the working precision itself |
| [`fits`](#fits) | whether a kernel reads a view of a command exactly in the precision it computes in, binary64 for a binary64 output and binary32 for any other |
| [`pad`](#pad) | fill the lanes after n elements up to the next whole vector |
| [`settle`](#settle) | store results side by side, blended with the previous outputs of the command |

---

## Types

### Row

```mach
pub rec Row {
    a: usize;
    b: usize;
    y: usize;
}
```

where the operands of one row begin

| Field | Type | |
| :--- | :--- | :--- |
| `a` | `usize` | first operand |
| `b` | `usize` | second operand |
| `y` | `usize` | output |

## Functions

### place

```mach
#[inline("always")]
pub fun place(c: *smll.backend.Command, i0: usize, i1: usize, i2: usize) Row
```

the row of a command at one coordinate of its first three axes

| Parameter | |
| :--- | :--- |
| `c` | validated command |
| `i0` | coordinate on the first axis |
| `i1` | coordinate on the second axis |
| `i2` | coordinate on the third axis |
| **returns** | first elements of its operands and output |

### gather

```mach
#[inline("always")]
pub fun gather[T](v: *smll.backend.View, at: usize, by: usize, n: usize, to: *T)
```

read elements of any storage no wider than the working precision. half goes through a call, since the kernels this is
part of do not know how the processor converts it

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `v` | view the elements belong to |
| `at` | first element |
| `by` | elements between neighbours, zero to repeat the first |
| `n` | element count |
| `to` | elements in the working precision |

### spread

```mach
#[inline("always")]
pub fun spread[T](v: *smll.backend.View, at: usize, by: usize, n: usize, from: *T)
```

write elements of the working precision into the storage of an output, rounding each once

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `v` | view of storage no wider than T |
| `at` | first element |
| `by` | elements between neighbours |
| `n` | element count |
| `from` | elements to write |

### native

```mach
#[inline("always")]
pub fun native[T](dtype: smll.backend.DType) u1
```

whether storage holds the working precision itself

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `dtype` | representation of the storage |
| **returns** | one when its elements are read and written in place |

### fits

```mach
pub fun fits(c: *smll.backend.Command, v: *smll.backend.View) u1
```

whether a kernel reads a view of a command exactly in the precision it computes in, binary64 for a binary64 output and
binary32 for any other

| Parameter | |
| :--- | :--- |
| `c` | validated command with a real output |
| `v` | view of one of its operands |
| **returns** | one when the elements are no wider than that precision |

### pad

```mach
#[inline("always")]
pub fun pad[T, V](z: *T, n: usize, value: T)
```

fill the lanes after n elements up to the next whole vector

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `[V]` | vector of T |
| `z` | elements, with room for whole vectors |
| `n` | element count |
| `value` | what the lanes left over hold |

### settle

```mach
#[inline("always")]
pub fun settle[T, V, L](c: *smll.backend.Command, at: usize, n: usize, from: *T, space: *T)
```

store results side by side, blended with the previous outputs of the command

| Parameter | |
| :--- | :--- |
| `[T]` | working precision |
| `[V]` | vector of T |
| `[L]` | array of as many T |
| `c` | command |
| `at` | first output |
| `n` | element count |
| `from` | results with room for whole vectors, already scaled, which the blend overwrites |
| `space` | room for as many elements |

