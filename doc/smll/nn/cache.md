[smll](../README.md) / [nn](README.md) / **cache**

# smll.nn.cache

the keys and values an attention has already computed, kept by position so that a new position costs one pass over
itself. it knows nothing of heads, angles or tokens, which stay with the model

Source: [`src/nn/cache.mach`](../../../src/nn/cache.mach)

Uses types from [`smll.backend`](../backend.md), [`smll.tensor`](../tensor.md).

| Type | | |
| :--- | :--- | :--- |
| [`Cache`](#cache) | `rec` | keys and values of a number of blocks, one row per position |

| Functions | |
| :--- | :--- |
| [`reserve_as`](#reserve_as) | reserve the rows of every block on a tape that outlives the passes reading them, in a chosen precision |
| [`reserve`](#reserve) | reserve the rows of every block on a tape that outlives the passes reading them |
| [`extend`](#extend) | write the rows of a pass at their positions and view every row held from then on |

---

## Types

### Cache

```mach
pub rec Cache {
    keys:     **smll.tensor.Tensor;
    values:   **smll.tensor.Tensor;
    blocks:   usize;
    capacity: usize;
}
```

keys and values of a number of blocks, one row per position

| Field | Type | |
| :--- | :--- | :--- |
| `keys` | `**smll.tensor.Tensor` | one tensor per block shaped [capacity, width] |
| `values` | `**smll.tensor.Tensor` | likewise |
| `blocks` | `usize` | number of blocks |
| `capacity` | `usize` | positions each tensor can hold |

## Functions

### reserve_as

```mach
pub fun reserve_as(t: *smll.tensor.Tape, c: *Cache, blocks: usize, capacity: usize, width: usize, dtype: smll.backend.DType) u1
```

reserve the rows of every block on a tape that outlives the passes reading them, in a chosen precision

| Parameter | |
| :--- | :--- |
| `t` | inference tape owning the rows, on its device |
| `c` | receives the cache |
| `blocks` | positive number of blocks |
| `capacity` | positive number of positions |
| `width` | positive number of elements in the keys, and in the values, of one position |
| `dtype` | element precision of every key and value tensor |
| **returns** | one on success, zero with the error on t |

### reserve

```mach
pub fun reserve(t: *smll.tensor.Tape, c: *Cache, blocks: usize, capacity: usize, width: usize) u1
```

reserve the rows of every block on a tape that outlives the passes reading them

| Parameter | |
| :--- | :--- |
| `t` | inference tape owning the rows, in its precision and on its device |
| `c` | receives the cache |
| `blocks` | positive number of blocks |
| `capacity` | positive number of positions |
| `width` | positive number of elements in the keys, and in the values, of one position |
| **returns** | one on success, zero with the error on t |

### extend

```mach
pub fun extend(t: *smll.tensor.Tape, store: *smll.tensor.Tensor, rows: *smll.tensor.Tensor, first: usize) *smll.tensor.Tensor
```

write the rows of a pass at their positions and view every row held from then on

| Parameter | |
| :--- | :--- |
| `t` | inference tape of the pass |
| `store` | keys or values of one block, on a tape that outlives t's use of them |
| `rows` | tensor shaped [1, fresh, ...] whose positions each fill one row |
| `first` | position of the first of them, with every row before it written already |
| **returns** | tensor shaped [1, first + fresh, ...] that borrows the store, or nil on failure |

