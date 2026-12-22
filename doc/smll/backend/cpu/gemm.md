[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **gemm**

# smll.backend.cpu.gemm

packed, cache-blocked matrix products in binary32 and binary64

operands are copied into contiguous panels, so any strides, transposes and broadcast batches take the same
register-tiled kernel. every output accumulates its contraction in blocks of fixed depth, in order, so the
result depends on neither the region a caller splits off nor the number of threads. the sums of separate
blocks may also be computed apart and settled in order, which shares a long contraction over a small output

a product with fewer rows or columns than a register tile, such as one row through a layer, is computed in
place when its inner loops walk contiguous memory, since packing would cost as much as the product

smll.backend.cpu.conv packs convolutions for the same register tiles, so the kernels, the packing loops and the
loops over contiguous memory are public

Source: [`src/backend/cpu/gemm.mach`](../../../../src/backend/cpu/gemm.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Product`](#product) | `rec` | one product y = alpha * a b + beta * y of an m by k matrix and a k by n matrix, addressed in elements |
| [`Region`](#region) | `rec` | rows and columns of the output one call computes |
| [`Kernel`](#kernel) | `rec` | register tiles of one to TILE_VECTORS vectors of columns, their contraction block and the kernels that fill them |

| Functions | |
| :--- | :--- |
| [`wide`](#wide) | whether the processor runs the wide kernels |
| [`single_kernel`](#single_kernel) | register tiles for binary32, eight lanes to a vector where the processor has them, otherwise four |
| [`double_kernel`](#double_kernel) | register tiles for binary64, four lanes to a vector where the processor has them, otherwise two |
| [`group`](#group) | copy STRANDS neighbouring elements in vectors |
| [`interleave`](#interleave) | lay strands of an operand side by side: out[q * width + l] = src[q * along + l * between] |
| [`blank`](#blank) | zero strands of a micro-panel that no operand fills |
| [`tile_width`](#tile_width) | columns of the tile that starts at column j of count: full tiles, then the fewest whole vectors that hold the rest |
| [`settle_row`](#settle_row) | write one row of sums over a contraction block into the output |
| [`dot`](#dot) | sum of a[d] * b[d] over n contiguous elements, in an order fixed by n alone |
| [`single`](#single) | compute one region of a binary32 product |
| [`double`](#double) | compute one region of a binary64 product |
| [`single_depths`](#single_depths) | contraction blocks of a binary32 product whose sums may be computed apart and settled in order |
| [`double_depths`](#double_depths) | contraction blocks of a binary64 product whose sums may be computed apart and settled in order |
| [`single_sums`](#single_sums) | compute the sums of some contraction blocks of a binary32 product without touching its output |
| [`double_sums`](#double_sums) | compute the sums of some contraction blocks of a binary64 product without touching its output |
| [`single_settle`](#single_settle) | blend block sums into the output of a binary32 product |
| [`double_settle`](#double_settle) | blend block sums into the output of a binary64 product |

---

## Constants

| Name | Type | Value | |
| :--- | :--- | :--- | :--- |
| `BLOCK_ROWS` | `usize` | `96` | rows of a packed left block, so it shares a 512 KiB L2 cache with a right block |
| `BLOCK_COLS` | `usize` | `240` | columns of a packed right block |
| `TILE` | `usize` | `96` | largest register tile in elements |
| `SCRATCH` | `usize` | `SINGLE_SCRATCH` where `SINGLE_SCRATCH > DOUBLE_SCRATCH`; `DOUBLE_SCRATCH` otherwise | bytes of packing space one thread needs for either precision |
| `ROW_UNIT` | `usize` | `TILE_ROWS` | least rows a caller should split off, so a region holds whole register tiles |
| `COLUMN_UNIT` | `usize` | `TILE_VECTORS * WIDE_SINGLE_LANES` | least columns a caller should split off, so a region holds whole register tiles of every kernel |
| `STRANDS` | `usize` | `4` | strands of an operand's memory handled together when they lie apart, so their reads advance side by side |

## Types

### Product

```mach
pub rec Product {
    m:       usize;
    n:       usize;
    k:       usize;
    a:       ptr;
    a_row:   usize;
    a_depth: usize;
    b:       ptr;
    b_depth: usize;
    b_col:   usize;
    y:       ptr;
    y_row:   usize;
    y_col:   usize;
    alpha:   f64;
    beta:    f64;
}
```

one product y = alpha * a b + beta * y of an m by k matrix and a k by n matrix, addressed in elements

| Field | Type | |
| :--- | :--- | :--- |
| `m` | `usize` | rows of a and y |
| `n` | `usize` | columns of b and y |
| `k` | `usize` | contraction length |
| `a` | `ptr` | element at row zero, depth zero of a |
| `a_row` | `usize` | distance between rows of a |
| `a_depth` | `usize` | distance along the contraction in a |
| `b` | `ptr` | element at depth zero, column zero of b |
| `b_depth` | `usize` | distance along the contraction in b |
| `b_col` | `usize` | distance between columns of b |
| `y` | `ptr` | element at row zero, column zero of y |
| `y_row` | `usize` | distance between rows of y |
| `y_col` | `usize` | distance between columns of y |
| `alpha` | `f64` | scale of the product |
| `beta` | `f64` | scale of the previous output, zero to overwrite without reading |

### Region

```mach
pub rec Region {
    row:  usize;
    rows: usize;
    col:  usize;
    cols: usize;
}
```

rows and columns of the output one call computes

| Field | Type | |
| :--- | :--- | :--- |
| `row` | `usize` | first row |
| `rows` | `usize` | number of rows |
| `col` | `usize` | first column |
| `cols` | `usize` | number of columns |

### Kernel

```mach
pub rec Kernel[T] {
    rows:  usize;
    lanes: usize;
    depth: usize;
    tiles: [TILE_VECTORS]fun(*T, *T, usize, *T);
}
```

register tiles of one to TILE_VECTORS vectors of columns, their contraction block and the kernels that fill them

| Field | Type | |
| :--- | :--- | :--- |
| `[T]` |  | element type |
| `rows` | `usize` | tile rows |
| `lanes` | `usize` | columns one vector holds |
| `depth` | `usize` | contraction block |
| `tiles` | `[TILE_VECTORS]fun(*T, *T, usize, *T)` | by vectors less one, computes rows by that many vectors of sums over depth from a left and a right micro-panel into a dense tile |

## Functions

### wide

```mach
pub fun wide() u1
```

whether the processor runs the wide kernels

| Parameter | |
| :--- | :--- |
| **returns** | one with avx2 and fma |

### single_kernel

```mach
pub fun single_kernel() Kernel[f32]
```

register tiles for binary32, eight lanes to a vector where the processor has them, otherwise four

| Parameter | |
| :--- | :--- |
| **returns** | tiles every call on this processor shares |

### double_kernel

```mach
pub fun double_kernel() Kernel[f64]
```

register tiles for binary64, four lanes to a vector where the processor has them, otherwise two

| Parameter | |
| :--- | :--- |
| **returns** | tiles every call on this processor shares |

### group

```mach
#[inline("always")]
pub fun group[T](to: *T, from: *T)
```

copy STRANDS neighbouring elements in vectors

| Parameter | |
| :--- | :--- |
| `[T]` | binary32 or binary64 |
| `to` | destination |
| `from` | source, which may not overlap it |

### interleave

```mach
#[param("out", "apart")]
pub fun interleave[T](src: *T, between: usize, along: i64, strands: usize, width: usize, length: usize, out: *T)
```

lay strands of an operand side by side: out[q * width + l] = src[q * along + l * between]

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `src` | first element of the first strand |
| `between` | elements between neighbouring strands |
| `along` | elements between the steps of a strand, negative to walk it backwards |
| `strands` | strands l to lay |
| `width` | elements between the steps in out, at least strands. those past the strands are left alone |
| `length` | steps q to lay |
| `out` | destination apart from src |

### blank

```mach
pub fun blank[T](strands: usize, width: usize, length: usize, out: *T)
```

zero strands of a micro-panel that no operand fills

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `strands` | neighbouring strands to clear |
| `width` | elements between the steps in out |
| `length` | steps to clear |
| `out` | first strand at the first step |

### tile_width

```mach
pub fun tile_width[T](s: *Kernel[T], j: usize, count: usize) usize
```

columns of the tile that starts at column j of count: full tiles, then the fewest whole vectors that hold the rest

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `s` | register tiles |
| `j` | first column of the tile, a multiple of the widest one |
| `count` | columns to cover |
| **returns** | lanes times one to three vectors |

### settle_row

```mach
pub fun settle_row[T](out: *T, by: usize, from: *T, n: usize, alpha: f64, beta: f64, first: u1)
```

write one row of sums over a contraction block into the output

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `out` | first output |
| `by` | elements between outputs |
| `from` | contiguous sums apart from the output |
| `n` | outputs |
| `alpha` | scale of the sums |
| `beta` | scale of the previous output, zero to overwrite without reading |
| `first` | whether this is the first block of the contraction. later ones add to what the first left |

### dot

```mach
#[inline("always")]
pub fun dot[T, V, L](a: *T, b: *T, n: usize) T
```

sum of a[d] * b[d] over n contiguous elements, in an order fixed by n alone

| Parameter | |
| :--- | :--- |
| `[T]` | element type |
| `[V]` | vector of T |
| `[L]` | array of the lanes of V |
| `a` | first operand |
| `b` | second operand |
| `n` | element count |
| **returns** | the sum, zero when n is zero |

### single

```mach
pub fun single(p: *Product, r: *Region, scratch: ptr)
```

compute one region of a binary32 product

| Parameter | |
| :--- | :--- |
| `p` | product over binary32 storage |
| `r` | rows and columns to write, disjoint from any other region computed concurrently |
| `scratch` | SCRATCH bytes private to the caller, aligned to a cache line |

### double

```mach
pub fun double(p: *Product, r: *Region, scratch: ptr)
```

compute one region of a binary64 product

| Parameter | |
| :--- | :--- |
| `p` | product over binary64 storage |
| `r` | rows and columns to write, disjoint from any other region computed concurrently |
| `scratch` | SCRATCH bytes private to the caller, aligned to a cache line |

### single_depths

```mach
pub fun single_depths(p: *Product) usize
```

contraction blocks of a binary32 product whose sums may be computed apart and settled in order

| Parameter | |
| :--- | :--- |
| `p` | product over binary32 storage |
| **returns** | number of blocks, zero for a product computed in place |

### double_depths

```mach
pub fun double_depths(p: *Product) usize
```

contraction blocks of a binary64 product whose sums may be computed apart and settled in order

| Parameter | |
| :--- | :--- |
| `p` | product over binary64 storage |
| **returns** | number of blocks, zero for a product computed in place |

### single_sums

```mach
pub fun single_sums(p: *Product, first: usize, count: usize, scratch: ptr, out: ptr)
```

compute the sums of some contraction blocks of a binary32 product without touching its output

| Parameter | |
| :--- | :--- |
| `p` | product over binary32 storage with single_depths blocks |
| `first` | first block |
| `count` | number of blocks |
| `scratch` | SCRATCH bytes private to the caller, aligned to a cache line |
| `out` | count times m times n elements private to the caller, a row-major matrix per block |

### double_sums

```mach
pub fun double_sums(p: *Product, first: usize, count: usize, scratch: ptr, out: ptr)
```

compute the sums of some contraction blocks of a binary64 product without touching its output

| Parameter | |
| :--- | :--- |
| `p` | product over binary64 storage with double_depths blocks |
| `first` | first block |
| `count` | number of blocks |
| `scratch` | SCRATCH bytes private to the caller, aligned to a cache line |
| `out` | count times m times n elements private to the caller, a row-major matrix per block |

### single_settle

```mach
pub fun single_settle(p: *Product, from: ptr, first: usize, count: usize)
```

blend block sums into the output of a binary32 product. settling every block once, in order, equals the whole region

| Parameter | |
| :--- | :--- |
| `p` | product over binary32 storage |
| `from` | sums written by single_sums for the same blocks |
| `first` | first block |
| `count` | number of blocks |

### double_settle

```mach
pub fun double_settle(p: *Product, from: ptr, first: usize, count: usize)
```

blend block sums into the output of a binary64 product. settling every block once, in order, equals the whole region

| Parameter | |
| :--- | :--- |
| `p` | product over binary64 storage |
| `from` | sums written by double_sums for the same blocks |
| `first` | first block |
| `count` | number of blocks |

