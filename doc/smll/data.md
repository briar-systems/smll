[smll](README.md) / **data**

# smll.data

index batches and differentiable row selection. keep the epoch tape alive while iterating batches

Source: [`src/data.mach`](../../src/data.mach)

| Type | | |
| :--- | :--- | :--- |
| [`Batches`](#batches) | `rec` | one epoch of indices drawn without replacement |
| [`Batch`](#batch) | `rec` | borrowed row indices for one batch |

| Functions | |
| :--- | :--- |
| [`batches`](#batches-1) | create an epoch with optional shuffling |
| [`next`](#next) | advance to the next batch including a partial final batch |
| [`gather`](#gather) | copy matrix rows for a batch and sum gradients of repeated indices on the tape's device |

---

## Types

### Batches

```mach
pub rec Batches {
    order:  *usize;
    count:  usize;
    width:  usize;
    cursor: usize;
}
```

one epoch of indices drawn without replacement

| Field | Type | |
| :--- | :--- | :--- |
| `order` | `*usize` | epoch-owned order of row indices |
| `count` | `usize` | total rows |
| `width` | `usize` | maximum rows per batch |
| `cursor` | `usize` | index of the next unread row |

### Batch

```mach
pub rec Batch {
    indices: *usize;
    count:   usize;
}
```

borrowed row indices for one batch

| Field | Type | |
| :--- | :--- | :--- |
| `indices` | `*usize` | pointer to count indices |
| `count` | `usize` | batch size, zero at end of iteration |

## Functions

### batches

```mach
pub fun batches(t: *Tape, count: usize, width: usize, rng: *std.rand.Rng) Batches
```

create an epoch with optional shuffling

| Parameter | |
| :--- | :--- |
| `t` | epoch tape owning the indices |
| `count` | positive dataset size |
| `width` | positive maximum batch size |
| `rng` | random stream or nil for sequential order |
| **returns** | iterator or empty iterator on failure |

### next

```mach
pub fun next(b: *Batches) Batch
```

advance to the next batch including a partial final batch

| Parameter | |
| :--- | :--- |
| `b` | mutable epoch iterator |
| **returns** | borrowed batch with zero count at end |

### gather

```mach
pub fun gather(t: *Tape, x: *Tensor, batch: Batch) *Tensor
```

copy matrix rows for a batch and sum gradients of repeated indices on the tape's device

| Parameter | |
| :--- | :--- |
| `t` | tape owning the result and any saved gradients |
| `x` | source matrix |
| `batch` | indices, copied to the device before returning |
| **returns** | matrix of selected rows or nil on failure |

