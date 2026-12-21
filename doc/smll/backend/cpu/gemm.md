[smll](../../README.md) / [backend](../README.md) / [cpu](README.md) / **gemm**

# smll.backend.cpu.gemm

packed, cache-blocked matrix products in binary32 and binary64

operands are copied into contiguous panels, so any strides, transposes and broadcast batches take the same
register-tiled kernel. every output accumulates its contraction in blocks of fixed depth, in order, so the
result depends on neither the region a caller splits off nor the number of threads. the sums of separate
blocks may also be computed apart and settled in order, which shares a long contraction over a small output

a product with fewer rows or columns than a register tile, such as one row through a layer, is computed in
place when its inner loops walk contiguous memory, since packing would cost as much as the product

Source: [`src/backend/cpu/gemm.mach`](../../../../src/backend/cpu/gemm.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Product`](#product) | `rec` | one product y = alpha * a b + beta * y of an m by k matrix and a k by n matrix, addressed in elements |
| [`Region`](#region) | `rec` | rows and columns of the output one call computes |

| Functions | |
| :--- | :--- |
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
| `SCRATCH` | `usize` | `SINGLE_SCRATCH` where `SINGLE_SCRATCH > DOUBLE_SCRATCH`; `DOUBLE_SCRATCH` otherwise | bytes of packing space one thread needs for either precision |
| `ROW_UNIT` | `usize` | `TILE_ROWS` | least rows a caller should split off, so a region holds whole register tiles |
| `COLUMN_UNIT` | `usize` | `TILE_VECTORS * WIDE_SINGLE_LANES` | least columns a caller should split off, so a region holds whole register tiles of every kernel |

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

## Functions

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

